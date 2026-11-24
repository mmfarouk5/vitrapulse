"""Opt-in service fixtures use a fresh PostgreSQL schema and private bucket per test."""

import os
import socket
import threading
import time
from uuid import uuid4

import numpy as np
import pytest
import wfdb


@pytest.fixture
def workflow(tmp_path):
    if os.getenv("VP_INTEGRATION") != "1":
        pytest.skip("Run scripts/test-workflow.sh for PostgreSQL and object storage")
    from fastapi.testclient import TestClient
    from psycopg.conninfo import make_conninfo

    from vitrapulse.bundle import fixture_bundle
    from vitrapulse.service.api import create_app
    from vitrapulse.service.storage import Settings, Store, provision_user
    from vitrapulse.service.worker import process_one
    from vitrapulse.signals import LEAD_ORDER

    suffix = uuid4().hex
    schema = "test_" + suffix
    base = Store(Settings.environment())
    with base.connect() as db:
        db.execute("CREATE SCHEMA " + schema)
    store = Store(
        Settings(
            make_conninfo(base.settings.dsn, options="-c search_path=" + schema),
            "vp-test-" + suffix,
            tmp_path / "fixture.pt",
            base.settings.endpoint,
        )
    )
    try:
        store.initialize_bucket()
        store.migrate()
        store.migrate()
        fixture_bundle(store.settings.bundle)
        tokens = {}
        with store.connect() as db:
            for pair in ("", "2"):
                p, tokens["patient" + pair] = provision_user(db, "patient")
                d, tokens["doctor" + pair] = provision_user(db, "doctor")
                db.execute("INSERT INTO doctor_assignment VALUES (%s,%s)", (p, d))
        wfdb.wrsamp(
            "synthetic",
            fs=100,
            units=["mV"] * 12,
            sig_name=list(LEAD_ORDER),
            p_signal=np.sin(np.arange(1000)[:, None] / 10 + np.arange(12)),
            fmt=["16"] * 12,
            write_dir=str(tmp_path),
        )

        def work(paused=False, fail=False):
            def broken(path):
                raise RuntimeError("fixture model unavailable")

            kwargs = {"loader": broken} if fail else {}
            return process_one(store, paused=paused, **kwargs)

        app = create_app(store)
        with TestClient(app, base_url="https://testserver") as client:
            yield dict(
                app=app,
                client=client,
                store=store,
                tokens=tokens,
                work=work,
                files=[tmp_path / "synthetic.hea", tmp_path / "synthetic.dat"],
            )
    finally:
        for item in store.objects.list_objects_v2(Bucket=store.settings.bucket).get(
            "Contents", []
        ):
            store.objects.delete_object(Bucket=store.settings.bucket, Key=item["Key"])
        store.objects.delete_bucket(Bucket=store.settings.bucket)
        with base.connect() as db:
            db.execute("DROP SCHEMA " + schema + " CASCADE")


@pytest.fixture
def live_workflow(workflow):
    import uvicorn

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(workflow["app"], access_log=False, log_level="warning")
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            yield dict(workflow, base_url=f"http://127.0.0.1:{sock.getsockname()[1]}")
        finally:
            server.should_exit = True
            thread.join(timeout=10)
