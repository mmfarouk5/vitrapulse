"""Service entry points built from environment settings and provisioned credentials."""

import json
import logging
import os
import re
import time
from argparse import ArgumentParser
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI

from vitrapulse.service.api import create_app
from vitrapulse.service.auth import Oidc
from vitrapulse.service.config import required
from vitrapulse.service.fhir import FhirHospital, FhirProfile, deliver
from vitrapulse.service.intake import Intake
from vitrapulse.service.jobs import Packages, SqsQueue, Worker, publish
from vitrapulse.service.observability import configure_tracing, event
from vitrapulse.service.storage import Database, IdentityStore, S3Waveforms


@dataclass(frozen=True)
class Settings:
    db: Database
    storage: S3Waveforms
    packages: Packages
    release: str
    endpoint: str | None

    @classmethod
    def load(cls) -> "Settings":
        endpoint = os.getenv("VP_AWS_ENDPOINT")
        if endpoint and urlsplit(endpoint).scheme != "https":
            raise ValueError("Waveform and queue endpoints require HTTPS")
        digest = required("VP_PACKAGE_SHA256")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("VP_PACKAGE_SHA256 must be the verified package digest")
        return cls(
            Database(required("VP_DATABASE_DSN")),
            S3Waveforms(
                required("VP_WAVEFORM_BUCKET"),
                required("VP_WAVEFORM_KMS_KEY"),
                endpoint=endpoint,
            ),
            Packages(Path(os.getenv("VP_PACKAGE_DIR", "artifacts/packages"))),
            digest,
            endpoint,
        )


def http_app() -> FastAPI:
    settings = Settings.load()
    issuer = Oidc(
        issuer=required("VP_OIDC_ISSUER"),
        audience=required("VP_OIDC_AUDIENCE"),
        jwks_url=required("VP_OIDC_JWKS_URL"),
    )
    origin = required("VP_PUBLIC_ORIGIN")
    if urlsplit(origin).scheme != "https":
        raise ValueError("Browser sessions require an HTTPS public origin")
    overlays = None
    if os.getenv("VP_ENABLE_EXPLANATIONS") == "1":
        from vitrapulse.service.explanations import Explanations

        overlays = Explanations(settings.db, settings.storage, settings.packages)
    return create_app(
        Intake(settings.db, settings.storage, settings.release),
        issuer,
        origin=origin,
        explanations=overlays,
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "component",
        choices=(
            "migrate",
            "migrate-identity",
            "api",
            "worker",
            "publisher",
            "delivery",
            "worker-ready",
        ),
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--heartbeat-file", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    configure_tracing(args.component)
    event("release_start", uuid4(), package=os.getenv("VP_PACKAGE_SHA256"))
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.component in {"migrate", "migrate-identity"}:
        identity = args.component == "migrate-identity"
        db = Database(required("VP_IDENTITY_DSN" if identity else "VP_DATABASE_DSN"))
        db.migrate(identity=identity)
        return
    if args.component == "api":
        uvicorn.run(
            http_app(),
            host="0.0.0.0",
            port=args.port,
            access_log=False,
            log_level="warning",
        )
        return
    settings = Settings.load()
    intake = Intake(settings.db, settings.storage, settings.release)
    if args.component in {"worker", "worker-ready"}:
        settings.packages.get(settings.release)
        intake.ready()
        if args.component == "worker-ready":
            return
    if args.component == "delivery":
        profile = FhirProfile(
            **json.loads(Path(required("VP_FHIR_PROFILE_FILE")).read_text())
        )
        identities = IdentityStore(Database(required("VP_IDENTITY_DSN")))
        with httpx.Client(
            headers={
                "Authorization": f"Bearer {required('VP_FHIR_TOKEN')}",
                "Accept": "application/fhir+json",
                "Content-Type": "application/fhir+json",
            },
            timeout=10.0,
        ) as client:
            hospital = FhirHospital(required("VP_FHIR_BASE_URL"), client, profile)
            while True:
                try:
                    worked = deliver(settings.db, identities, hospital)
                except Exception:  # noqa: BLE001 - supervise restarts without logging request data
                    event(
                        "delivery_retry",
                        uuid4(),
                        level=logging.WARNING,
                        code="delivery_unavailable",
                    )
                    worked = False
                if not worked:
                    time.sleep(1)
    queue = SqsQueue(required("VP_INFERENCE_QUEUE_URL"), endpoint=settings.endpoint)
    if args.component == "worker":
        failed = SqsQueue(required("VP_FAILED_QUEUE_URL"), endpoint=settings.endpoint)
        worker = Worker(
            settings.db,
            settings.storage,
            queue,
            settings.packages,
            failed,
            repeat_on_all_flat=bool(os.getenv("VP_REPEAT_RULE_APPROVAL")),
        )
    if args.component == "worker" and args.heartbeat_file is not None:
        args.heartbeat_file.touch()
    iterations = 0
    while True:
        try:
            if args.component == "worker":
                worked = worker.once()
                if args.heartbeat_file is not None:
                    if iterations % 6 == 0:
                        intake.ready()
                    args.heartbeat_file.touch()
            else:
                if iterations % 30 == 0:
                    intake.reconcile(datetime.now(UTC) - timedelta(minutes=2))
                worked = publish(settings.db, queue)
        except Exception:  # noqa: BLE001 - supervise restarts without logging request data
            event(
                "workflow_retry",
                uuid4(),
                level=logging.WARNING,
                code="workflow_unavailable",
            )
            worked = False
        iterations += 1
        if not worked:
            time.sleep(1)
