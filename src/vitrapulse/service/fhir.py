"""Deliver signed reviews through an approved FHIR R4 transaction profile."""

from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit
from uuid import UUID, uuid5

import httpx
from psycopg.types.json import Jsonb

from vitrapulse.labels.mapping import LABEL_ORDER
from vitrapulse.service.observability import stage
from vitrapulse.service.storage import Database, IdentityStore, Row


@dataclass(frozen=True)
class FhirProfile:
    approval: str
    identifier_system: str
    code_system: str
    report_code: str
    report_profile: str
    observation_profile: str
    observation_codes: dict[str, str]

    def __post_init__(self) -> None:
        if (
            not all(
                s.strip()
                for s in (
                    self.approval,
                    self.identifier_system,
                    self.code_system,
                    self.report_code,
                    self.report_profile,
                    self.observation_profile,
                )
            )
            or set(self.observation_codes) != set(LABEL_ORDER)
            or not all(self.observation_codes.values())
        ):
            raise ValueError("An approved hospital profile and codes are required")


def make_bundle(row: Row, subject: str, profile: FhirProfile) -> Row:
    report_id = row["report_id"]
    review_id = str(row["review_id"])
    findings = row["findings"]
    if tuple(entry["label"] for entry in findings) != LABEL_ORDER:
        raise ValueError("unexpected_signed_findings")
    reviewed_version = int(row["version"])
    status = "final" if reviewed_version == 1 else "amended"
    observations = []
    for item in findings:
        observation_id = str(uuid5(report_id, item["label"]))
        observations.append(
            {
                "resourceType": "Observation",
                "id": observation_id,
                "status": status,
                "meta": {"profile": [profile.observation_profile]},
                "subject": {"reference": subject},
                "code": {
                    "coding": [
                        {
                            "system": profile.code_system,
                            "code": profile.observation_codes[item["label"]],
                        }
                    ]
                },
                "valueCodeableConcept": {"text": item["decision"]},
                "note": [{"text": "Reviewer recorded uncertainty"}]
                if item["uncertainty"]
                else [],
            }
        )
    report = {
        "resourceType": "DiagnosticReport",
        "id": str(report_id),
        "status": status,
        "meta": {"profile": [profile.report_profile]},
        "identifier": [
            {"system": f"{profile.identifier_system}/report", "value": str(report_id)},
            {"system": f"{profile.identifier_system}/review", "value": review_id},
            {
                "system": f"{profile.identifier_system}/version",
                "value": str(reviewed_version),
            },
        ],
        "code": {
            "coding": [{"system": profile.code_system, "code": profile.report_code}]
        },
        "subject": {"reference": subject},
        "effectiveDateTime": row["captured_at"].isoformat(),
        "issued": row["signed_at"].isoformat(),
        "result": [{"reference": f"Observation/{item['id']}"} for item in observations],
    }
    return {
        "resourceType": "Bundle",
        "type": "transaction",
        "entry": [
            {
                "resource": item,
                "request": {
                    "method": "PUT",
                    "url": f"{item['resourceType']}/{item['id']}",
                },
            }
            for item in [*observations, report]
        ],
    }


class Hospital(Protocol):
    def send(self, row: Row, subject: str) -> Row: ...


@dataclass
class FhirHospital:
    base_url: str
    client: httpx.Client
    profile: FhirProfile

    def __post_init__(self) -> None:
        if urlsplit(self.base_url).scheme != "https":
            raise ValueError("FHIR delivery requires HTTPS")

    def send(self, row: Row, subject: str) -> Row:
        report_id: UUID = row["report_id"]
        report_url = f"{self.base_url.rstrip('/')}/DiagnosticReport/{report_id}"
        response = self.client.get(report_url)
        match_etag = None
        if response.status_code != 404:
            response.raise_for_status()
            existing = response.json()
            if (
                existing.get("id") != str(report_id)
                or existing.get("subject", {}).get("reference") != subject
            ):
                raise ValueError("hospital_report_identity_mismatch")
            known = {
                item["system"]: item["value"]
                for item in existing.get("identifier", [])
                if "system" in item and "value" in item
            }
            review = known.get(f"{self.profile.identifier_system}/review")
            if review == str(row["review_id"]):
                return {
                    "report_id": str(report_id),
                    "review_id": review,
                    "reconciled": True,
                    "hospital_version": existing.get("meta", {}).get("versionId"),
                }
            match_etag = response.headers.get("etag")
            if (
                review != str(row["prior_id"])
                or known.get(f"{self.profile.identifier_system}/version")
                != str(row["version"] - 1)
                or not match_etag
            ):
                raise ValueError("hospital_report_version_conflict")
        elif row["prior_id"] is not None:
            raise ValueError("hospital_report_predecessor_missing")
        bundle = make_bundle(row, subject, self.profile)
        if match_etag:
            bundle["entry"][-1]["request"]["ifMatch"] = match_etag
        sent = self.client.post(self.base_url.rstrip("/"), json=bundle)
        sent.raise_for_status()
        doc = sent.json()
        entries = doc.get("entry", [])
        if (
            doc.get("type") != "transaction-response"
            or len(entries) != len(bundle["entry"])
            or not all(
                item.get("response", {}).get("status", "").startswith("2")
                for item in entries
            )
        ):
            raise ValueError("invalid_hospital_transaction_response")
        report = entries[-1]["response"]
        return {
            "report_id": str(report_id),
            "review_id": str(row["review_id"]),
            "reconciled": False,
            "hospital_version": report.get("etag"),
        }


def deliver(db: Database, identities: IdentityStore, hospital: Hospital) -> bool:
    with db.transaction() as conn:
        row = conn.execute("""
            SELECT d.*, v.version, v.prior_id, v.findings, v.signed_at, r.captured_at,
                   r.site, r.patient_ref, r.correlation_id, r.release_sha256
            FROM vp_deliveries d JOIN vp_reviews v ON d.review_id = v.id
            JOIN vp_recordings r ON v.recording_id = r.id
            LEFT JOIN vp_deliveries p ON p.review_id = v.prior_id
            WHERE d.delivered_at IS NULL AND d.next_attempt_at <= now()
              AND (v.prior_id IS NULL OR p.delivered_at IS NOT NULL)
            ORDER BY d.next_attempt_at, d.review_id LIMIT 1 FOR UPDATE OF d SKIP LOCKED
            """).fetchone()
        if row is None:
            return False
        try:
            with stage(
                "hospital_delivery",
                row["correlation_id"],
                package=row["release_sha256"],
            ):
                subject = identities.resolve(row["site"], row["patient_ref"])
                receipt = hospital.send(row, subject)
        except (httpx.HTTPError, ValueError):
            conn.execute(
                """
                UPDATE vp_deliveries SET attempts = attempts + 1,
                    next_attempt_at = now() + make_interval(secs => LEAST(1800, 5 * (1 << LEAST(attempts, 9))))
                    WHERE review_id = %s
                """,
                (row["review_id"],),
            )
        else:
            conn.execute(
                """
                UPDATE vp_deliveries SET attempts = attempts + 1, delivered_at = now(), receipt = %s
                WHERE review_id = %s
                """,
                (Jsonb(receipt), row["review_id"]),
            )
    return True
