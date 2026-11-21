"""Release only signed versions and link corrections to a prior approved review."""

from dataclasses import dataclass
from typing import Literal
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field, field_validator

from vitrapulse.labels.mapping import LABEL_ORDER
from vitrapulse.service.auth import Actor
from vitrapulse.service.intake import Conflict, Missing, accessible_record, audit
from vitrapulse.service.storage import Database, Row


class Finding(BaseModel):
    label: str
    decision: Literal["present", "absent", "indeterminate"]
    uncertainty: bool


class SignInput(BaseModel):
    prior_id: UUID | None = None
    findings: list[Finding] = Field(min_length=7, max_length=7)

    @field_validator("findings")
    @classmethod
    def validate_order(cls, findings: list[Finding]) -> list[Finding]:
        if tuple(item.label for item in findings) != LABEL_ORDER:
            raise ValueError("Supply one decision per finding in class order")
        return findings


def signed_report(row: Row) -> Row:
    return {
        "id": row["id"],
        "version": row["version"],
        "prior_id": row["prior_id"],
        "findings": row["findings"],
        "signed_at": row["signed_at"],
    }


@dataclass(frozen=True)
class Reviews:
    db: Database

    def latest(self, actor: Actor, recording_id: UUID) -> Row | None:
        accessible_record(self.db, actor, recording_id)
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT id, version, prior_id, findings, signed_at FROM vp_reviews
                WHERE recording_id = %s ORDER BY version DESC LIMIT 1
                """,
                (recording_id,),
            ).fetchone()
        return signed_report(row) if row else None

    def queue(self, actor: Actor) -> list[Row]:
        if actor.role != "clinician":
            raise Missing
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT r.id, r.captured_at FROM vp_recordings r
                JOIN vp_results p ON p.job_id = r.job_id
                WHERE r.site = %s AND r.patient_ref = ANY(%s) AND NOT EXISTS (
                    SELECT 1 FROM vp_reviews v WHERE v.recording_id = r.id
                ) ORDER BY r.captured_at, r.id LIMIT 100
                """,
                (actor.site, list(actor.patient_refs)),
            ).fetchall()
            audit(conn, actor.subject, "list_review_queue", None, True)
        return rows

    def context(self, actor: Actor, recording: UUID) -> Row:
        record = accessible_record(self.db, actor, recording, clinical=True)
        with self.db.transaction() as conn:
            result = conn.execute(
                """
                SELECT package_sha256, package_version, scores, thresholds, flags, quality
                FROM vp_results WHERE job_id = %s
                """,
                (record["job_id"],),
            ).fetchone()
        if result is None:
            raise Missing
        return {
            **result,
            "waveform_sha256": record["waveform_sha256"],
            "object_version": record["object_version"],
            "class_order": LABEL_ORDER,
        }

    def sign(self, actor: Actor, recording: UUID, request: SignInput) -> Row:
        record = accessible_record(self.db, actor, recording, clinical=True)
        with self.db.transaction() as conn:
            conn.execute(
                "SELECT id FROM vp_recordings WHERE id = %s FOR UPDATE", (recording,)
            )
            if not conn.execute(
                "SELECT job_id FROM vp_results WHERE job_id = %s", (record["job_id"],)
            ).fetchone():
                raise Conflict
            prior = conn.execute(
                """
                SELECT id, version FROM vp_reviews WHERE recording_id = %s ORDER BY version DESC LIMIT 1
                """,
                (recording,),
            ).fetchone()
            if request.prior_id != (prior["id"] if prior else None):
                raise Conflict
            review_id = uuid4()
            row = conn.execute(
                """
                INSERT INTO vp_reviews (id, recording_id, version, prior_id, reviewer_sub, findings)
                VALUES (%s, %s, %s, %s, %s, %s) RETURNING *
                """,
                (
                    review_id,
                    recording,
                    prior["version"] + 1 if prior else 1,
                    request.prior_id,
                    actor.subject,
                    Jsonb([finding.model_dump() for finding in request.findings]),
                ),
            ).fetchone()
            conn.execute(
                "INSERT INTO vp_deliveries (review_id, report_id) VALUES (%s, %s)",
                (review_id, recording),
            )
            audit(conn, actor.subject, "sign_review", recording, True)
        if row is None:
            raise RuntimeError("signed_version_missing")
        return signed_report(row)
