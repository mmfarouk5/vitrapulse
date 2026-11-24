"""Initialize a development installation, provision accounts or run a worker."""

import argparse
import json
import logging
import os
import time
from uuid import UUID

import psycopg
from botocore.exceptions import BotoCoreError, ClientError

from vitrapulse.bundle import fixture_bundle
from vitrapulse.logging import configure_logging
from vitrapulse.service.storage import Settings, Store, provision_user
from vitrapulse.service.worker import process_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init")
    init.add_argument("--fixture-bundle", action="store_true")
    user = sub.add_parser("user")
    user.add_argument("role", choices=("patient", "doctor"))
    assignment = sub.add_parser("assign")
    assignment.add_argument("patient", type=UUID)
    assignment.add_argument("doctor", type=UUID)
    worker = sub.add_parser("worker")
    worker.add_argument("--once", action="store_true")
    worker.add_argument("--paused", action="store_true")
    args = parser.parse_args()
    configure_logging()
    store = Store(Settings.environment())
    if args.action == "init":
        store.migrate()
        store.initialize_bucket()
        if args.fixture_bundle and not store.settings.bundle.exists():
            store.settings.bundle.parent.mkdir(parents=True, exist_ok=True)
            fixture_bundle(store.settings.bundle)
    elif args.action == "user":
        with store.connect() as db:
            uid, token = provision_user(db, args.role)
        print(json.dumps({"id": str(uid), "token": token}))
    elif args.action == "assign":
        with store.connect() as db:
            if not db.execute(
                "SELECT 1 FROM app_user WHERE id=%s AND role='doctor'", (args.doctor,)
            ).fetchone():
                parser.error("Doctor account required")
            db.execute(
                """INSERT INTO doctor_assignment VALUES (%s,%s) ON CONFLICT(patient_id)
                        DO UPDATE SET doctor_id=excluded.doctor_id""",
                (args.patient, args.doctor),
            )
    else:
        store.check_private()
        while True:
            try:
                worked = process_one(
                    store, paused=args.paused or os.getenv("VP_SCORING_PAUSED") == "1"
                )
            except (BotoCoreError, ClientError, psycopg.OperationalError):
                if args.once:
                    raise
                logging.getLogger("vitrapulse.worker").warning(
                    "Storage unavailable; retrying queued job"
                )
                worked = False
            if args.once:
                break
            if not worked:
                time.sleep(1)


if __name__ == "__main__":
    main()
