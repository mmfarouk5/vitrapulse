"""Reserve recording IDs and atomically publish ready recordings and inference jobs."""

import re
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import Literal
from uuid import UUID, uuid4

import numpy as np
from pydantic import AwareDatetime, BaseModel, Field, field_validator

from vitrapulse.data.artifacts import json_bytes
from vitrapulse.data.ptbxl import LEAD_ORDER
from vitrapulse.service.auth import Actor
from vitrapulse.service.observability import stage
from vitrapulse.service.storage import Connection, Database, Row, Waveforms
from vitrapulse.serving import RATE, SHAPE

_IDEMPOTENCY = re.compile(r"[A-Za-z0-9_.:-]{1,128}")


class RecordingInput(BaseModel):
    patient_ref: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")
    captured_at: AwareDatetime
    device: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    leads: tuple[str, ...]
    rate: Literal[100]
    units: Literal["mV"]
    waveform: list[list[float]] = Field(min_length=12, max_length=12)

    @field_validator("leads")
    @classmethod
    def check_leads(cls, leads: tuple[str, ...]) -> tuple[str, ...]:
        if leads != LEAD_ORDER:
            raise ValueError("Expected all 12 leads in the configured order")
        return leads

    @field_validator("waveform")
    @classmethod
    def check_waveform(cls, waveform: list[list[float]]) -> list[list[float]]:
        if any(len(lead) != SHAPE[1] for lead in waveform):
            raise ValueError("Expected 1,000 millivolt samples per lead")
        arr = np.asarray(waveform, dtype=np.float64)
        if not np.isfinite(arr).all() or (np.abs(arr) > np.finfo(np.float32).max).any():
            raise ValueError("Expected finite millivolt samples")
        return waveform

    def serialize(self) -> tuple[bytes, str]:
        raw = np.asarray(self.waveform, dtype="<f4").tobytes()
        digest = sha256(raw).hexdigest()
        return raw, sha256(
            json_bytes(
                {
                    "sha256": digest,
                    "captured_at": self.captured_at.timestamp(),
                    "device": self.device,
                    "patient_ref": self.patient_ref,
                    "rate": RATE,
                    "units": "mV",
                    "lead_order": LEAD_ORDER,
                }
            )
        ).hexdigest()


class Forbidden(Exception):
    pass


class Conflict(Exception):
    pass


class Missing(Exception):
    pass


@dataclass(frozen=True)
class IntakeResult:
    recording_id: UUID
    job_id: UUID

    @property
    def status_url(self) -> str:
        return f"/jobs/{self.job_id}"


def audit(
    conn: Connection,
    subject: str,
    action: str,
    recording_id: UUID | None,
    allowed: bool,
) -> None:
    conn.execute(
        "INSERT INTO vp_audit (subject, action, recording_id, allowed) VALUES (%s, %s, %s, %s)",
        (subject, action, recording_id, allowed),
    )


@dataclass(frozen=True)
class Intake:
    db: Database
    storage: Waveforms
    release: str

    def ready(self) -> None:
        self.db.ready()
        self.storage.ready()

    def submit(
        self, actor: Actor, recording: RecordingInput, key: str, correlation: UUID
    ) -> IntakeResult:
        if not _IDEMPOTENCY.fullmatch(key):
            raise ValueError("Invalid idempotency key")
        if not actor.can_submit(actor.site, recording.patient_ref):
            with self.db.transaction() as conn:
                audit(conn, actor.subject, "submit", None, False)
            raise Forbidden
        payload, payload_digest = recording.serialize()
        waveform_digest = sha256(payload).hexdigest()
        recording_id, job_id = uuid4(), uuid4()
        # Reserve outside external I/O so a crashed upload can be reconciled.
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO vp_recordings (
                    id, job_id, owner_sub, patient_ref, site, device, captured_at, idempotency_key,
                    payload_sha256, waveform_sha256, object_key, release_sha256, correlation_id
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (owner_sub, idempotency_key) DO NOTHING
                """,
                (
                    recording_id,
                    job_id,
                    actor.subject,
                    recording.patient_ref,
                    actor.site,
                    recording.device,
                    recording.captured_at,
                    key,
                    payload_digest,
                    waveform_digest,
                    f"recordings/{recording_id}.f32le",
                    self.release,
                    correlation,
                ),
            )
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM vp_recordings WHERE owner_sub = %s AND idempotency_key = %s FOR UPDATE
                """,
                (actor.subject, key),
            ).fetchone()
            if row is None:
                raise RuntimeError("recording_reservation_missing")
            allowed = (
                row["payload_sha256"] == payload_digest and row["site"] == actor.site
            )
            audit(conn, actor.subject, "submit", row["id"], allowed)
            if allowed and row["object_version"] is None:
                self._finalize(conn, row, payload)
        if not allowed:
            raise Conflict
        return IntakeResult(row["id"], row["job_id"])

    def _finalize(
        self, conn: Connection, row: Row, payload: bytes | None = None
    ) -> bool:
        key, digest = row["object_key"], row["waveform_sha256"]
        version = self.storage.latest(key)
        if version is None:
            if payload is None:
                return False
            version = self.storage.put(key, payload, digest)
        self.storage.read(key, version, digest)
        conn.execute(
            "UPDATE vp_recordings SET object_version = %s WHERE id = %s",
            (version, row["id"]),
        )
        conn.execute(
            "INSERT INTO vp_jobs (id, recording_id, state) VALUES (%s, %s, 'queued')",
            (row["job_id"], row["id"]),
        )
        conn.execute("INSERT INTO vp_outbox (job_id) VALUES (%s)", (row["job_id"],))
        return True

    def reconcile(self, since: datetime, *, limit: int = 50) -> int:
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM vp_recordings WHERE object_version IS NULL AND created_at <= %s
                  AND reconcile_after <= now()
                ORDER BY reconcile_after LIMIT %s FOR UPDATE SKIP LOCKED
                """,
                (since, limit),
            ).fetchall()
            recovered = 0
            for row in rows:
                try:
                    with (
                        conn.transaction(),
                        stage("upload_reconcile", row["correlation_id"]),
                    ):
                        if self._finalize(conn, row):
                            recovered += 1
                            continue
                except Exception:  # noqa: BLE001, S110 - stage already logged the failed upload
                    pass
                conn.execute(
                    """
                    UPDATE vp_recordings SET reconcile_after = now() + interval '5 minutes' WHERE id = %s
                    """,
                    (row["id"],),
                )
            return recovered


def accessible_record(
    db: Database,
    actor: Actor,
    key: UUID,
    *,
    by_job: bool = False,
    clinical: bool = False,
) -> Row:
    query = "SELECT * FROM vp_recordings WHERE id = %s AND object_version IS NOT NULL"
    if by_job:
        query = "SELECT * FROM vp_recordings WHERE job_id = %s AND object_version IS NOT NULL"
    with db.transaction() as conn:
        row = conn.execute(query, (key,)).fetchone()
        allowed = row is not None and actor.permits(row, clinical=clinical)
        audit(
            conn,
            actor.subject,
            "read_clinical" if clinical else "read_recording",
            row["id"] if row else None,
            allowed,
        )
    if row is None or not allowed:
        raise Missing
    return row
