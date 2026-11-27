"""Initialize a development installation, provision accounts or run a worker."""

import argparse
import getpass
import json
import logging
import os
import sys
import time
from uuid import UUID

import psycopg
from botocore.exceptions import BotoCoreError, ClientError

from vitrapulse.bundle import fixture_bundle
from vitrapulse.logging import configure_logging
from vitrapulse.service.accounts import invite_doctor, normalize_email, set_credentials
from vitrapulse.service.storage import Settings, Store, provision_user
from vitrapulse.service.worker import process_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init")
    init.add_argument("--fixture-bundle", action="store_true")
    user = sub.add_parser("user")
    user.add_argument("role", choices=("patient", "doctor"))
    info = sub.add_parser("user-info", help="Read account status for local tooling")
    info.add_argument("user_id", type=UUID)
    invite = sub.add_parser(
        "invite-doctor", help="Create a doctor registration invitation"
    )
    invite.add_argument("email")
    credentials = sub.add_parser(
        "set-password", help="Add email sign-in to an existing account"
    )
    credentials.add_argument("user_id", type=UUID)
    credentials.add_argument("email")
    assignment = sub.add_parser("assign")
    assignment.add_argument("patient", type=UUID)
    assignment.add_argument("doctor", type=UUID)
    worker = sub.add_parser("worker")
    worker.add_argument("--once", action="store_true")
    worker.add_argument("--paused", action="store_true")
    args = parser.parse_args()
    configure_logging()
    try:
        settings = Settings.environment()
    except KeyError as error:
        hint = (
            " For the local demo, use ./scripts/run-local invite-doctor EMAIL."
            if args.action == "invite-doctor"
            else ""
        )
        parser.error(f"Missing environment variable {error.args[0]}.{hint}")
    store = Store(settings)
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
    elif args.action == "user-info":
        with store.connect() as db:
            account = db.execute(
                """SELECT u.deleted_at IS NOT NULL AS deleted,c.email FROM app_user u
                   LEFT JOIN account_credentials c ON c.user_id=u.id WHERE u.id=%s""",
                (args.user_id,),
            ).fetchone()
        if account is None:
            parser.error("Account ID does not exist")
        print(json.dumps(account))
    elif args.action in ("invite-doctor", "set-password"):
        try:
            email = normalize_email(args.email)
        except ValueError as error:
            parser.error(str(error))
        if args.action == "invite-doctor":
            with store.connect() as db:
                if db.execute(
                    "SELECT 1 FROM account_credentials WHERE email=%s", (email,)
                ).fetchone():
                    parser.error("An account already uses this email")
                token = invite_doctor(db, email)
            print(json.dumps({"email": email, "invitation": token}))
        else:
            password = (
                getpass.getpass()
                if sys.stdin.isatty()
                else sys.stdin.readline().rstrip("\n")
            )
            if not 12 <= len(password) <= 128:
                parser.error("Use a password with 12 to 128 characters")
            try:
                with store.connect() as db:
                    if not db.execute(
                        "SELECT id FROM app_user WHERE id=%s AND deleted_at IS NULL FOR UPDATE",
                        (args.user_id,),
                    ).fetchone():
                        parser.error("Active account ID required")
                    set_credentials(db, args.user_id, email, password, replace=True)
                    db.execute(
                        "DELETE FROM account_session WHERE user_id=%s", (args.user_id,)
                    )
            except psycopg.errors.UniqueViolation:
                parser.error("An account already uses this email")
            except psycopg.errors.ForeignKeyViolation:
                parser.error("Account ID does not exist")
    elif args.action == "assign":
        with store.connect() as db:
            if not db.execute(
                "SELECT 1 FROM app_user WHERE id=%s AND role='patient' AND deleted_at IS NULL FOR SHARE",
                (args.patient,),
            ).fetchone():
                parser.error("Active patient account required")
            if not db.execute(
                "SELECT 1 FROM app_user WHERE id=%s AND role='doctor' AND deleted_at IS NULL FOR SHARE",
                (args.doctor,),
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
