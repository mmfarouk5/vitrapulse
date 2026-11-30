import re
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import psycopg
import pytest


def auth(w, role):
    return {"Authorization": "Bearer " + w["tokens"][role]}


def upload(w, *, key=None, payload=None, doctor_id="assigned"):
    if doctor_id == "assigned":
        doctor_id = (
            w["client"]
            .get("/api/doctors", headers=auth(w, "patient"))
            .json()["assigned_doctor_id"]
        )
    parts = payload or [(p.name, p.read_bytes()) for p in w["files"]]
    return w["client"].post(
        "/api/recordings",
        headers={**auth(w, "patient"), "Idempotency-Key": str(key or uuid4())},
        files=[("files", item) for item in parts],
        data={"doctor_id": doctor_id} if doctor_id is not None else None,
    )


def test_frontend_files_require_cache_revalidation(workflow):
    client = workflow["client"]
    home = client.get("/")
    assert home.status_code == 200
    assert home.headers["cache-control"] == "no-cache"
    prefix = re.search(r'src="(/static/[a-f0-9]{16})/app\.js"', home.text)
    assert prefix is not None
    static = prefix[1]
    assert f'href="{static}/styles.css"' in home.text
    for path in (f"{static}/styles.css", f"{static}/app.js", f"{static}/patient.js"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache"

    path = f"{static}/patient.js"
    response = client.get(path, headers={"If-None-Match": '"old-ui"'})
    assert response.status_code == 200
    assert response.content == client.get("/static/patient.js").content
    current = client.get(path, headers={"If-None-Match": response.headers["etag"]})
    assert current.status_code == 304
    assert current.headers["cache-control"] == "no-cache"


def test_email_accounts_and_session_boundaries(workflow):
    from vitrapulse.service.accounts import SESSION_COOKIE, invite_doctor

    c = workflow["client"]
    headers = {"X-VitraPulse-Request": "1"}
    account = {
        "name": "  Test Patient  ",
        "email": "Patient@Example.Test",
        "password": "fixture passphrase",
        "role": "patient",
    }
    assert c.post("/api/auth/register", json=account).status_code == 403
    nameless = {key: value for key, value in account.items() if key != "name"}
    assert (
        c.post("/api/auth/register", headers=headers, json=nameless).status_code == 422
    )
    invalid = c.post(
        "/api/auth/register", headers=headers, json={**account, "email": "invalid"}
    )
    assert invalid.status_code == 422 and account["password"] not in invalid.text
    patient = c.post("/api/auth/register", headers=headers, json=account)
    assert patient.status_code == 201, patient.text
    assert patient.json()["email"] == "patient@example.test"
    assert patient.json()["name"] == "Test Patient"
    assert "HttpOnly" in patient.headers["set-cookie"]
    assert "Secure" in patient.headers["set-cookie"]
    assert patient.headers["cache-control"] == "no-store"
    profile = c.get("/api/me").json()
    assert (profile["role"], profile["name"]) == ("patient", "Test Patient")
    parts = [("files", (file.name, file.read_bytes())) for file in workflow["files"]]
    assert c.post("/api/recordings", files=parts).status_code == 403
    assert c.post("/api/recordings", headers=headers, files=parts).status_code == 422
    selected = c.get("/api/doctors").json()["doctors"][0]["id"]
    recording = c.post(
        "/api/recordings", headers=headers, files=parts, data={"doctor_id": selected}
    )
    assert recording.status_code == 201, recording.text
    assert (
        c.get("/api/me", headers={"X-VitraPulse-Account": str(uuid4())}).status_code
        == 401
    )
    assert (
        c.post("/api/auth/register", headers=headers, json=account).status_code == 409
    )
    assert c.post("/api/auth/logout").status_code == 403
    token = c.cookies.get(SESSION_COOKIE)
    assert c.post("/api/auth/logout", headers=headers).status_code == 204
    c.cookies.set(SESSION_COOKIE, token)
    assert c.get("/api/me").status_code == 401
    c.cookies.clear()

    doctor = {
        **account,
        "name": "Test Doctor",
        "email": "doctor@example.test",
        "role": "doctor",
    }
    assert c.post("/api/auth/register", headers=headers, json=doctor).status_code == 403
    with workflow["store"].connect() as db:
        invitation = invite_doctor(db, doctor["email"])
    doctor["invitation"] = invitation
    assert (
        c.post(
            "/api/auth/register", headers=headers, json={**doctor, "name": "  "}
        ).status_code
        == 422
    )
    assert (
        c.post(
            "/api/auth/register",
            headers=headers,
            json={**doctor, "email": "other@example.test"},
        ).status_code
        == 403
    )
    registered_doctor = c.post("/api/auth/register", headers=headers, json=doctor)
    assert registered_doctor.status_code == 201
    assert registered_doctor.json()["name"] == "Test Doctor"
    assert c.get("/api/me").json()["role"] == "doctor"
    assert c.get("/api/recordings").json() == []
    with workflow["store"].connect() as db:
        db.execute(
            "INSERT INTO doctor_assignment VALUES (%s,%s)",
            (patient.json()["id"], registered_doctor.json()["id"]),
        )
    assert c.get("/api/recordings").json() == []
    selected_role = next(
        role
        for role in ("doctor", "doctor2")
        if c.get("/api/me", headers=auth(workflow, role)).json()["id"] == selected
    )
    assert (
        c.get("/api/recordings", headers=auth(workflow, selected_role)).json()[0]["id"]
        == recording.json()["id"]
    )
    assert c.post("/api/auth/register", headers=headers, json=doctor).status_code == 403
    assert c.post("/api/auth/logout", headers=headers).status_code == 204
    assert (
        c.post(
            "/api/auth/login", headers=headers, json={**doctor, "password": "incorrect"}
        ).status_code
        == 401
    )
    assert c.post("/api/auth/login", headers=headers, json=doctor).status_code == 200
    profile = c.get("/api/me").json()
    assert (profile["role"], profile["name"]) == ("doctor", "Test Doctor")
    with workflow["store"].connect() as db:
        db.execute("UPDATE account_session SET expires_at=now()")
    assert c.get("/api/me").status_code == 401


def test_patient_selects_doctor_for_one_recording(workflow):
    w = workflow
    c = w["client"]
    patient, default, selected = (
        c.get("/api/me", headers=auth(w, role)).json()["id"]
        for role in ("patient", "doctor", "doctor2")
    )
    assert c.get("/api/doctors").status_code == 401
    assert c.get("/api/doctors", headers=auth(w, "doctor")).status_code == 403
    directory = c.get("/api/doctors", headers=auth(w, "patient")).json()
    assert directory["assigned_doctor_id"] == default
    assert {doctor["id"] for doctor in directory["doctors"]} == {default, selected}

    key = uuid4()
    for invalid in (None, "", patient, str(uuid4()), "not-a-uuid"):
        assert upload(w, key=key, doctor_id=invalid).status_code == 422
    assert c.get("/api/recordings", headers=auth(w, "patient")).json() == []
    item = upload(w, key=key, doctor_id=selected)
    assert item.status_code == 201, item.text
    assert upload(w, key=key, doctor_id=selected).json() == item.json()
    assert upload(w, key=key, doctor_id=default).status_code == 409
    assert upload(w, key=key, doctor_id=None).status_code == 422
    fallback = upload(w, doctor_id=default).json()["id"]
    rid = item.json()["id"]
    path = "/api/recordings/" + rid
    for role, expected in (("doctor", fallback), ("doctor2", rid)):
        listing = c.get("/api/recordings", headers=auth(w, role)).json()
        assert [record["id"] for record in listing] == [expected]
    assert c.get(path, headers=auth(w, "patient")).json()["reviewer"]["id"] == selected
    assert c.get(path, headers=auth(w, "patient2")).status_code == 404
    assert c.get(path + "/original", headers=auth(w, "doctor")).status_code == 404
    assert c.get(path + "/original", headers=auth(w, "doctor2")).status_code == 200


def test_account_deletion_preserves_signed_report_and_removes_doctor_from_directory(
    workflow,
):
    w = workflow
    client = w["client"]
    doctor = {**auth(w, "doctor"), "X-VitraPulse-Request": "1"}
    patient = {**auth(w, "patient"), "X-VitraPulse-Request": "1"}
    doctor_id = client.get("/api/me", headers=doctor).json()["id"]
    patient_id = client.get("/api/me", headers=patient).json()["id"]
    rid = upload(w).json()["id"]
    path = "/api/recordings/" + rid
    assert (
        client.request(
            "DELETE", "/api/auth/account", headers=doctor, json={}
        ).status_code
        == 409
    )
    assert client.patch(
        "/api/auth/profile", headers=doctor, json={"name": "Signing Doctor"}
    ).is_success
    assert client.post(
        path + "/release",
        headers=doctor,
        json={"findings": "Signed fixture", "expected_version": 0},
    ).is_success
    report = client.get(path + "/report", headers=patient).json()
    assert report["findings"] == "Signed fixture"
    assert report["signer_name"] == "Signing Doctor"
    assert report["signed_at"]
    assert "author" not in report and doctor_id not in report.values()
    assert client.get(path + "/report", headers=doctor).json()["author"] == doctor_id
    assert client.patch(
        "/api/auth/profile", headers=doctor, json={"name": "Updated Doctor"}
    ).is_success
    assert client.get(path + "/report", headers=patient).json() == report
    assert (
        client.request(
            "DELETE", "/api/auth/account", headers=doctor, json={}
        ).status_code
        == 204
    )
    assert client.get(path, headers=doctor).status_code == 401
    directory = client.get("/api/doctors", headers=patient).json()
    assert directory["assigned_doctor_id"] is None
    assert doctor_id not in [item["id"] for item in directory["doctors"]]
    assert upload(w, doctor_id=doctor_id).status_code == 422
    assert client.get(path + "/report", headers=patient).json() == report
    assert (
        client.get(path, headers=patient).json()["reviewer"]["label"]
        == "Deleted doctor"
    )
    assert (
        client.request(
            "DELETE", "/api/auth/account", headers=patient, json={}
        ).status_code
        == 204
    )
    assert client.get(path, headers=patient).status_code == 401
    with w["store"].connect() as db:
        assert (
            db.execute(
                "SELECT author,findings FROM signed_report WHERE recording_id=%s",
                (rid,),
            ).fetchone()["findings"]
            == "Signed fixture"
        )
        events = db.execute(
            "SELECT actor_id::text FROM audit_event WHERE action='account_delete'"
        ).fetchall()
        assert {event["actor_id"] for event in events} == {doctor_id, patient_id}


def test_private_workflow(workflow):
    w = workflow
    c = w["client"]
    key = uuid4()
    item = upload(w, key=key)
    assert item.status_code == 201, item.text
    rid = item.json()["id"]
    path = "/api/recordings/" + rid
    assert item.json() == {"id": rid, "status": "Received"}
    assert upload(w, key=key).json() == item.json()
    assert c.get(path).status_code == 401
    for role in ("doctor2", "patient2"):
        assert c.get("/api/recordings", headers=auth(w, role)).json() == []
        for suffix in ("", "/original", "/scores", "/report"):
            assert c.get(path + suffix, headers=auth(w, role)).status_code in (403, 404)
        assert c.post(
            path + "/explanations", json={"target": "MI"}, headers=auth(w, role)
        ).status_code in (403, 404)
    d, p = auth(w, "doctor"), auth(w, "patient")
    assert c.get(path + "/report", headers=p).status_code == 404
    assert len(c.get(path + "/original", headers=d).json()["leads"]) == 12
    assert w["work"]()
    assert not w["work"]()
    scores = c.get(path + "/scores", headers=d).json()
    assert (
        sum(s >= t for s, t in zip(scores["scores"], scores["thresholds"], strict=True))
        >= 2
    )
    assert c.get(path + "/scores", headers=p).status_code == 403
    assert c.put(
        path + "/draft", json={"findings": "Independent observation"}, headers=d
    ).is_success
    detail = c.get(path, headers=p).json()
    doctor_id = c.get("/api/me", headers=d).json()["id"]
    assert detail == {
        "id": rid,
        "status": "Waiting for doctor",
        "reviewer": {"id": doctor_id, "label": "Doctor " + doctor_id},
    }
    assert c.get(path + "/report", headers=p).status_code == 404
    assert c.post(path + "/explanations", json={"target": "MI"}, headers=d).is_success
    payload = {"findings": "Independent observation", "expected_version": 0}

    def sign():
        return c.post(path + "/release", json=payload, headers=d)

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: sign(), range(2)))
    assert [r.json()["version"] for r in results] == [1, 1]
    assert c.delete(path, headers=p).status_code == 409
    assert c.get(path, headers=p).json()["status"] == "Report ready"
    assert c.get(path + "/report", headers=p).json()["findings"] == payload["findings"]
    assert (
        c.post(
            path + "/release",
            json={"findings": "Correction", "expected_version": 1},
            headers=d,
        ).json()["version"]
        == 2
    )
    with w["store"].connect() as db:
        assert db.execute("SELECT count(*) n FROM prediction").fetchone()["n"] == 1
        assert db.execute("SELECT count(*) n FROM explanation").fetchone()["n"] == 1
        assert db.execute("SELECT count(*) n FROM signed_report").fetchone()["n"] == 2
        assert (
            db.execute(
                "SELECT count(*) n FROM audit_event WHERE action='release'"
            ).fetchone()["n"]
            == 1
        )
        with pytest.raises(psycopg.Error):
            db.execute("DELETE FROM signed_report")
        db.rollback()


@pytest.mark.parametrize("mode", ["paused", "failed", "short", "long", "constant"])
def test_manual_review(workflow, mode):
    w = workflow
    parts = [(p.name, p.read_bytes()) for p in w["files"]]
    if mode in ("short", "long"):
        length = 800 if mode == "short" else 1200
        header = (
            parts[0][1]
            .replace(b"1000\n", str(length).encode() + b"\n", 1)
            .replace(b"1000\r", str(length).encode() + b"\r", 1)
        )
        parts[0] = (parts[0][0], header)
        parts[1] = (parts[1][0], (parts[1][1] * 2)[: length * 24])
    elif mode == "constant":
        parts[1] = (parts[1][0], bytes(len(parts[1][1])))
    rid = upload(w, payload=parts).json()["id"]
    assert w["work"](paused=mode == "paused", fail=mode == "failed")
    path = "/api/recordings/" + rid
    d = auth(w, "doctor")
    assert w["client"].get(path, headers=d).json()["worker_state"] == (
        mode if mode in ("paused", "failed") else "manual_review"
    )
    assert w["client"].get(path + "/original", headers=d).is_success
    assert w["client"].get(path + "/scores", headers=d).status_code == 409
    assert (
        w["client"]
        .post(
            path + "/release",
            json={"findings": "Reviewed original", "expected_version": 0},
            headers=d,
        )
        .is_success
    )


def test_partial_object_failure_can_resume(workflow, monkeypatch):
    from botocore.exceptions import EndpointConnectionError

    w = workflow
    store = w["store"]
    put = store.put

    def broken(key, data, digest):
        if key.endswith("/1"):
            raise EndpointConnectionError(endpoint_url="fixture")
        put(key, data, digest)

    key = uuid4()
    with monkeypatch.context() as m:
        m.setattr(store, "put", broken)
        assert upload(w, key=key).status_code == 503
    assert w["client"].get("/api/recordings", headers=auth(w, "doctor")).json() == []
    assert upload(w, key=key).status_code == 201
    assert w["work"]()


def test_stored_input_matches_training_and_logs_are_aggregate(workflow, caplog):
    import logging

    import httpx
    import numpy as np

    from vitrapulse.devices import prepare_upload
    from vitrapulse.service.worker import original
    from vitrapulse.signals import prepare_signal
    from vitrapulse.waveforms import read_wfdb

    w = workflow
    logger = logging.getLogger("vitrapulse")
    logger.addHandler(caplog.handler)
    try:
        rid = upload(w).json()["id"]
        assert w["work"]()
    finally:
        logger.removeHandler(caplog.handler)
    with w["store"].connect() as db:
        row = db.execute("SELECT * FROM recording WHERE id=%s", (rid,)).fetchone()
    trained = prepare_signal(read_wfdb(w["files"][0])).model_input_mv
    np.testing.assert_array_equal(
        prepare_upload(original(w["store"], row)).model_input_mv, trained
    )
    key = row["files"][0]["key"]
    endpoint = w["store"].settings.endpoint
    assert httpx.get(f"{endpoint}/{w['store'].settings.bucket}/{key}").status_code in (
        401,
        403,
    )
    events = [
        r
        for r in caplog.records
        if r.name in ("vitrapulse.upload", "vitrapulse.worker")
    ]
    assert {r.name for r in events} == {"vitrapulse.upload", "vitrapulse.worker"}
    assert all(r.correlation_id == str(row["request_id"]) for r in events)
    assert all(
        str(row["patient_id"]) not in r.getMessage() and rid not in r.getMessage()
        for r in events
    )
    assert not any(token in caplog.text for token in w["tokens"].values())


def test_worker_entrypoint_and_independent_release(workflow):
    import os
    import subprocess
    import sys

    w = workflow
    settings = w["store"].settings
    env = {
        **os.environ,
        "VP_DATABASE_URL": settings.dsn,
        "VP_BUCKET": settings.bucket,
        "VP_S3_ENDPOINT": settings.endpoint,
        "VP_BUNDLE": str(settings.bundle),
    }
    rid = upload(w).json()["id"]
    subprocess.run(
        [sys.executable, "-m", "vitrapulse.service", "worker", "--once"],
        env=env,
        check=True,
    )
    path = "/api/recordings/" + rid
    d = auth(w, "doctor")
    assert w["client"].get(path + "/scores", headers=d).is_success
    settings.bundle.unlink()
    assert (
        w["client"]
        .post(path + "/explanations", json={"target": "MI"}, headers=d)
        .status_code
        == 409
    )
    assert (
        w["client"]
        .post(
            path + "/release",
            json={"findings": "Original reviewed", "expected_version": 0},
            headers=d,
        )
        .is_success
    )
    assert (
        w["client"].get(path + "/report", headers=auth(w, "patient")).json()["version"]
        == 1
    )


def test_native_500hz_patient_trace_is_reviewable_while_scoring_is_gated(
    workflow, tmp_path
):
    import numpy as np
    import wfdb

    from vitrapulse.signals import LEAD_ORDER

    w = workflow
    wfdb.wrsamp(
        "highrate",
        fs=500,
        units=["mV"] * 12,
        sig_name=list(LEAD_ORDER),
        p_signal=np.sin(np.arange(5000)[:, None] / 50 + np.arange(12)),
        fmt=["16"] * 12,
        write_dir=str(tmp_path),
    )
    rid = upload(
        w,
        payload=[(p.name, p.read_bytes()) for p in sorted(tmp_path.glob("highrate.*"))],
    ).json()["id"]
    assert w["work"]()
    d = auth(w, "doctor")
    path = "/api/recordings/" + rid
    assert (
        w["client"].get(path, headers=d).json()["reason"] == "unvalidated_500hz_profile"
    )
    assert w["client"].get(path + "/scores", headers=d).status_code == 409
    leads = w["client"].get(path + "/original", headers=d).json()["leads"]
    assert len(leads) == 12 and all(
        lead["rate_hz"] == 500 and len(lead["samples"]) == 5000 for lead in leads
    )


def test_run_bundle_worker_parity(workflow):
    """Use a downloaded Kaggle run when supplied, or a saved fixture in CI."""
    import os
    import shutil
    from pathlib import Path

    import numpy as np
    import torch
    import wfdb

    from vitrapulse.bundle import load_bundle

    w = workflow
    bundle = w["store"].settings.bundle
    if directory := os.getenv("VP_ACCEPTANCE_RUN"):
        downloaded = Path(directory) / "bundle.pt"
        shutil.copyfile(downloaded, bundle)
        reference, _ = load_bundle(downloaded)
    else:
        reference, _ = load_bundle(bundle)
    samples, _ = wfdb.rdsamp(str(w["files"][0].with_suffix("")))
    with torch.inference_mode():
        expected = reference(
            torch.tensor(samples.T, dtype=torch.float32)[None]
        ).sigmoid()[0]
    recording = upload(w)
    assert recording.status_code == 201
    assert w["work"]()
    result = w["client"].get(
        f"/api/recordings/{recording.json()['id']}/scores", headers=auth(w, "doctor")
    )
    assert result.is_success
    np.testing.assert_allclose(
        result.json()["scores"], expected.numpy(), rtol=0, atol=1e-7
    )


@pytest.mark.parametrize("processed", [False, True])
def test_patient_deletes_unsigned_upload(workflow, processed):
    w = workflow
    client = w["client"]
    key = uuid4()
    rid = upload(w, key=key).json()["id"]
    path = "/api/recordings/" + rid
    patient, doctor = auth(w, "patient"), auth(w, "doctor")
    if processed:
        assert w["work"]()
        assert client.put(
            path + "/draft", json={"findings": "Draft"}, headers=doctor
        ).is_success
        assert client.post(
            path + "/explanations", json={"target": "MI"}, headers=doctor
        ).is_success
    assert client.delete(path).status_code == 401
    assert client.delete(path, headers=doctor).status_code == 403
    assert client.delete(path, headers=auth(w, "patient2")).status_code == 404
    assert client.delete(path, headers=patient).status_code == 204
    assert client.delete(path, headers=patient).status_code == 204
    assert upload(w, key=key).status_code == 409
    for actor in (patient, doctor):
        assert client.get("/api/recordings", headers=actor).json() == []
        assert client.get(path, headers=actor).status_code == 404
    assert client.get(path + "/original", headers=doctor).status_code == 404
    assert (
        client.post(
            path + "/release",
            json={"findings": "Late", "expected_version": 0},
            headers=doctor,
        ).status_code
        == 404
    )
    assert w["work"]()
    assert not w["work"]()
    store = w["store"]
    assert not store.objects.list_objects_v2(Bucket=store.settings.bucket).get(
        "Contents"
    )
    with store.connect() as db:
        for table in ("inference_job", "prediction", "explanation", "review"):
            assert db.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"] == 0
