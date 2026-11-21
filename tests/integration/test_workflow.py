"""Exercise the clinical workflow with PostgreSQL and synthetic external adapters."""

import json
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace
from typing import cast
from uuid import UUID, uuid4

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from vitrapulse.data.ptbxl import LEAD_ORDER
from vitrapulse.labels.mapping import LABEL_ORDER
from vitrapulse.service.api import create_app
from vitrapulse.service.auth import Actor
from vitrapulse.service.drift import (
    read_observed,
    read_signed,
    review_samples,
    reviewed_snapshot,
    signed_performance,
)
from vitrapulse.service.fhir import FhirHospital, FhirProfile, deliver
from vitrapulse.service.intake import Intake
from vitrapulse.service.jobs import Delivery, JobMessage, Packages, Worker, publish
from vitrapulse.service.operations import verify_restore
from vitrapulse.service.storage import Database, IdentityStore, Row

pytestmark = pytest.mark.integration


@dataclass
class MemoryWaveforms:
    objects: dict[str, tuple[str, bytes]] = field(default_factory=dict)
    fail_read: bool = False

    def ready(self) -> None:
        return

    def put(self, key: str, payload: bytes, digest: str) -> str:
        assert sha256(payload).hexdigest() == digest
        version = str(uuid4())
        self.objects[key] = version, payload
        return version

    def latest(self, key: str) -> str | None:
        return self.objects[key][0] if key in self.objects else None

    def read(self, key: str, version: str, digest: str) -> bytes:
        if self.fail_read:
            raise OSError("simulated interruption")
        stored, payload = self.objects[key]
        assert stored == version and sha256(payload).hexdigest() == digest
        return payload


@dataclass
class MemoryQueue:
    pending: list[JobMessage] = field(default_factory=list)
    lose_ack: bool = False
    lose_publish: bool = False
    attempts: int = 0

    def send(self, message: JobMessage) -> None:
        self.pending.append(message)
        if self.lose_publish:
            self.lose_publish = False
            raise OSError("simulated lost publication confirmation")

    def receive(self) -> Delivery | None:
        if not self.pending:
            return None
        self.attempts += 1
        return Delivery(self.pending[0].encode(), "receipt", self.attempts)

    def ack(self, receipt: str) -> None:
        assert receipt == "receipt"
        if self.lose_ack:
            self.lose_ack = False
            raise OSError("simulated lost ack")
        self.pending.pop(0)


class FakePackages:
    @staticmethod
    def get(digest: str) -> SimpleNamespace:
        return SimpleNamespace(
            package=SimpleNamespace(version=digest[:8], thresholds=(0.5,) * 7),
            scores=lambda _: np.array([[0.49, 0.5, 0.51, 0.9, 0.1, 0.3, 0.99]]),
        )


@pytest.fixture
def clinical_db() -> Iterator[Database]:
    dsn = os.getenv("VP_TEST_DATABASE_DSN")
    if not dsn:
        pytest.skip("VP_TEST_DATABASE_DSN is not configured")
    if not str(conninfo_to_dict(dsn).get("dbname", "")).startswith("vp_test"):
        pytest.fail("Use a disposable database whose name starts with vp_test")
    base = Database(dsn)
    schema = "test_" + uuid4().hex
    with base.transaction() as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    db = Database(make_conninfo(dsn, options=f"-csearch_path={schema}"))
    try:
        db.migrate()
        yield db
    finally:
        with base.transaction() as conn:
            conn.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
            )


def _payload() -> Row:
    trace = np.tile(0.5 * np.sin(np.arange(1000, dtype=float) * 0.1), (12, 1))
    return {
        "patient_ref": "patient-one",
        "captured_at": "2026-11-21T10:00:00+00:00",
        "device": "synthetic-ecg",
        "leads": LEAD_ORDER,
        "rate": 100,
        "units": "mV",
        "waveform": trace.tolist(),
    }


def _client(
    db: Database, waveforms: MemoryWaveforms, digest: str = "a" * 64
) -> TestClient:
    grants = frozenset({"patient-one"})
    actors = {
        "patient_one": Actor("one", "patient", "site", grants),
        "patient_two": Actor("two", "patient", "site", frozenset({"patient-two"})),
        "clinician": Actor("doctor", "clinician", "site", grants),
        "operations": Actor("operations", "operations", "site", grants),
    }
    return TestClient(
        create_app(
            Intake(db, waveforms, digest),
            actors.__getitem__,
            origin="https://test.invalid",
        )
    )


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_concurrent_intake_retry_worker_replay_and_signed_amendment(
    clinical_db: Database,
) -> None:
    waveforms, queue, failed = MemoryWaveforms(), MemoryQueue(), MemoryQueue()
    client = _client(clinical_db, waveforms)
    recording_payload = _payload()
    headers = {**_auth("patient_one"), "Idempotency-Key": "initial"}

    def submit() -> httpx.Response:
        return cast(
            httpx.Response,
            client.post("/recordings", json=recording_payload, headers=headers),
        )

    with ThreadPoolExecutor(max_workers=2) as workers:
        one, two = [result for result in workers.map(lambda _: submit(), range(2))]
    assert one.status_code == two.status_code == 202
    assert one.json() == two.json()
    assert len(waveforms.objects) == 1
    accepted = one.json()
    recording_id, job_id = accepted["recording_id"], accepted["job_id"]
    record_path, review_path = f"/recordings/{recording_id}", f"/reviews/{recording_id}"
    assert (
        client.post(
            "/recordings",
            json={**recording_payload, "device": "changed"},
            headers=headers,
        ).status_code
        == 409
    )
    bad = client.post(
        "/recordings", json={**recording_payload, "leads": ["I"]}, headers=headers
    )
    assert bad.status_code == 422 and bad.json()["detail"][0]["field"] == "body.leads"
    assert (
        client.post(
            "/recordings", json={**recording_payload, "rate": 500}, headers=headers
        ).status_code
        == 422
    )
    assert client.get(record_path, headers=_auth("patient_one")).json()[
        "waveform"
    ] == pytest.approx(np.asarray(recording_payload["waveform"]), abs=1e-6)
    assert (
        client.get(record_path + "/report", headers=_auth("patient_one")).json() is None
    )
    assert client.get(record_path, headers=_auth("patient_two")).status_code == 404
    assert (
        client.get(record_path + "/report", headers=_auth("patient_two")).status_code
        == 404
    )
    assert (
        client.get(f"/jobs/{job_id}/events", headers=_auth("patient_two")).status_code
        == 404
    )
    assert (
        client.get(
            f"/patient/recordings/{recording_id}", headers=_auth("patient_one")
        ).status_code
        == 200
    )
    assert (
        client.get(
            f"/patient/recordings/{recording_id}", headers=_auth("patient_two")
        ).status_code
        == 404
    )
    assert client.get(review_path, headers=_auth("patient_one")).status_code == 404
    assert (
        client.get(
            review_path + "/explanation?target=MI&method=grad-cam",
            headers=_auth("patient_one"),
        ).status_code
        == 404
    )

    queue.lose_publish = True
    with pytest.raises(OSError, match="publication confirmation"):
        publish(clinical_db, queue)
    assert publish(clinical_db, queue)
    assert not publish(clinical_db, queue)
    worker = Worker(
        clinical_db, waveforms, queue, cast(Packages, FakePackages()), failed
    )
    queue.lose_ack = True
    with pytest.raises(OSError, match="lost ack"):
        worker.once()
    assert worker.once()
    assert worker.once()
    assert not worker.once()
    queue_response = client.get("/reviews", headers=_auth("clinician"))
    assert queue_response.status_code == 200 and len(queue_response.json()) == 1
    assert (
        client.get(
            "/clinician/review/" + recording_id, headers=_auth("clinician")
        ).status_code
        == 200
    )
    assert (
        client.get(review_path, headers=_auth("clinician")).json()["flags"][1] is True
    )
    current = client.get(f"/jobs/{job_id}/events", headers=_auth("patient_one"))
    assert current.status_code == 200 and '"state":"complete"' in current.text
    assert "scores" not in current.text and "findings" not in current.text

    profile = FhirProfile(
        "synthetic test",
        "urn:example:vp",
        "urn:example:codes",
        "ecg",
        "urn:example:report",
        "urn:example:obs",
        dict(zip(LABEL_ORDER, LABEL_ORDER, strict=True)),
    )
    clinical_db.migrate(identity=True)
    with clinical_db.transaction() as conn:
        conn.execute(
            "INSERT INTO vp_hospital_identity VALUES ('patient-one', 'site', 'Patient/test-example')"
        )
    hospital_report: Row | None = None
    hospital_versions: list[Row] = []
    outage, lose_ack = True, True

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal hospital_report, lose_ack
        if outage:
            return httpx.Response(503)
        if request.method == "GET":
            if hospital_report is None:
                return httpx.Response(404)
            return httpx.Response(
                200,
                json=hospital_report,
                headers={"etag": f'W/"{len(hospital_versions)}"'},
            )
        bundle = json.loads(request.content)
        assert len(bundle["entry"]) == 8
        entry = bundle["entry"][-1]
        if hospital_report:
            assert "ifMatch" in entry["request"]
        hospital_report = entry["resource"]
        hospital_versions.append(hospital_report)
        hospital_report["meta"]["versionId"] = str(len(hospital_versions))
        if lose_ack:
            lose_ack = False
            raise httpx.ReadTimeout("lost acknowledgement")
        return httpx.Response(
            200,
            json={
                "type": "transaction-response",
                "entry": [{"response": {"status": "200 OK", "etag": "2"}}] * 8,
            },
        )

    findings = [
        {"label": label, "decision": "absent", "uncertainty": False}
        for label in LABEL_ORDER
    ]
    assert (
        client.post(
            review_path + "/sign",
            json={"findings": findings},
            headers=_auth("patient_one"),
        ).status_code
        == 404
    )
    signed = client.post(
        review_path + "/sign", json={"findings": findings}, headers=_auth("clinician")
    )
    assert signed.status_code == 201
    first = signed.json()
    assert (
        client.get(record_path + "/report", headers=_auth("patient_one")).json()
        == first
    )
    assert (
        client.post(
            review_path + "/sign",
            json={"findings": findings},
            headers=_auth("clinician"),
        ).status_code
        == 409
    )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        hospital = FhirHospital("https://hospital.invalid/fhir", http, profile)
        identity = IdentityStore(clinical_db)
        for step in range(3):
            assert deliver(clinical_db, identity, hospital)
            if step < 2:
                with clinical_db.transaction() as conn:
                    conn.execute("UPDATE vp_deliveries SET next_attempt_at = now()")
            outage = False
        assert len(hospital_versions) == 1
        findings[1]["decision"] = "present"
        correction = client.post(
            review_path + "/sign",
            json={"findings": findings, "prior_id": first["id"]},
            headers=_auth("clinician"),
        )
        assert correction.status_code == 201 and correction.json()["version"] == 2
        assert deliver(clinical_db, identity, hospital)
        assert not deliver(clinical_db, identity, hospital)
    assert hospital_versions[0]["id"] == hospital_versions[1]["id"] == recording_id
    assert hospital_versions[1]["status"] == "amended"
    assert (
        client.get(record_path + "/report", headers=_auth("patient_one")).json()[
            "prior_id"
        ]
        == first["id"]
    )
    with clinical_db.transaction() as conn:
        rows = conn.execute(
            "SELECT receipt FROM vp_deliveries ORDER BY attempts DESC"
        ).fetchall()
        assert len(rows) == 2 and rows[0]["receipt"]["reconciled"]
        result = conn.execute(
            "SELECT job_id, package_sha256 FROM vp_results"
        ).fetchone()
        assert result is not None and result == {
            "job_id": UUID(job_id),
            "package_sha256": "a" * 64,
        }
    assert client.get("/metrics", headers=_auth("operations")).status_code == 200
    assert client.get("/metrics", headers=_auth("patient_one")).status_code == 404
    start = datetime.now(UTC) - timedelta(minutes=5)
    observed = read_observed(clinical_db, start, "a" * 64)
    entries = next(iter(observed["groups"].values()))
    assert len(entries["score_MI"]) == len(entries["signal_rms_mv"]) == 1
    metrics = signed_performance(read_signed(clinical_db, start))["groups"][0]
    assert metrics["signed_count"] == 1 and metrics["classes"]["MI"]["sensitivity"] == 1
    assert review_samples(clinical_db, start, 10)[0]["reason"] == "disputed"
    snapshot = reviewed_snapshot(clinical_db, start, "synthetic approval", "test-v1")
    assert snapshot[0]["review_version"] == 2
    _, original = next(iter(waveforms.objects.values()))
    evidence = verify_restore(
        clinical_db, waveforms, UUID(recording_id), sha256(original).hexdigest()
    )
    assert evidence["review_version"] == 2 and evidence["receipt_restored"]


def test_upload_reconciliation_and_package_assignment_survive_new_release(
    clinical_db: Database,
) -> None:
    waveforms = MemoryWaveforms(fail_read=True)
    payload = _payload()
    headers = {**_auth("patient_one"), "Idempotency-Key": "interrupted"}
    with pytest.raises(OSError, match="interruption"):
        _client(clinical_db, waveforms).post(
            "/recordings", json=payload, headers=headers
        )
    assert len(waveforms.objects) == 1
    waveforms.fail_read = False
    intake = Intake(clinical_db, waveforms, "b" * 64)
    assert intake.reconcile(datetime.now(UTC) + timedelta(seconds=1)) == 1
    replay = _client(clinical_db, waveforms, "b" * 64).post(
        "/recordings", json=payload, headers=headers
    )
    assert replay.status_code == 202
    queue, failed = MemoryQueue(), MemoryQueue()
    assert publish(clinical_db, queue) and queue.pending[0].package == "a" * 64
    waveforms.fail_read = True
    worker = Worker(
        clinical_db,
        waveforms,
        queue,
        cast(Packages, FakePackages()),
        failed,
        max_attempts=2,
    )
    with pytest.raises(OSError, match="interruption"):
        worker.once()
    assert worker.once()
    assert not queue.pending and len(failed.pending) == 1
    assert (
        _client(clinical_db, waveforms)
        .get(replay.json()["status_url"], headers=_auth("patient_one"))
        .json()["state"]
        == "failed"
    )
