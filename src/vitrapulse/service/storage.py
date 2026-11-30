"""Transactional PostgreSQL records and checksum-verified private S3 objects."""

import hashlib
import os
import secrets
import uuid
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import boto3
import psycopg
from botocore.exceptions import ClientError
from psycopg.rows import dict_row


@dataclass(frozen=True)
class Settings:
    dsn: str
    bucket: str
    bundle: Path
    endpoint: str | None = None

    @classmethod
    def environment(cls):
        return cls(
            os.environ["VP_DATABASE_URL"],
            os.environ["VP_BUCKET"],
            Path(os.environ["VP_BUNDLE"]),
            os.getenv("VP_S3_ENDPOINT"),
        )


class Store:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.objects = boto3.client(
            "s3",
            endpoint_url=settings.endpoint,
            region_name=os.getenv("AWS_REGION", "us-east-1"),
        )

    def connect(self):
        return psycopg.connect(self.settings.dsn, row_factory=dict_row)

    def migrate(self):
        with self.connect() as db:
            db.execute("SELECT pg_advisory_xact_lock(83412635)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS schema_version (version integer PRIMARY KEY)"
            )
            if not db.execute(
                "SELECT 1 FROM schema_version WHERE version=1"
            ).fetchone():
                db.execute(
                    files(__package__).joinpath("001_review.sql").read_text(),
                    prepare=False,
                )
                db.execute("INSERT INTO schema_version VALUES (1)")
            if not db.execute(
                "SELECT 1 FROM schema_version WHERE version=2"
            ).fetchone():
                db.execute(
                    "ALTER TABLE recording ADD COLUMN deleted boolean NOT NULL DEFAULT false"
                )
                db.execute(
                    """CREATE INDEX recording_cleanup ON recording(created_at)
                       WHERE deleted AND files!='[]'::jsonb"""
                )
                db.execute("INSERT INTO schema_version VALUES (2)")
            if not db.execute(
                "SELECT 1 FROM schema_version WHERE version=3"
            ).fetchone():
                db.execute(
                    files(__package__).joinpath("003_accounts.sql").read_text(),
                    prepare=False,
                )
                db.execute("INSERT INTO schema_version VALUES (3)")
            if not db.execute(
                "SELECT 1 FROM schema_version WHERE version=4"
            ).fetchone():
                db.execute(
                    files(__package__).joinpath("004_recording_doctor.sql").read_text(),
                    prepare=False,
                )
                db.execute("INSERT INTO schema_version VALUES (4)")
            if not db.execute(
                "SELECT 1 FROM schema_version WHERE version=5"
            ).fetchone():
                db.execute(
                    files(__package__).joinpath("005_profile.sql").read_text(),
                    prepare=False,
                )
                db.execute("INSERT INTO schema_version VALUES (5)")
            if not db.execute(
                "SELECT 1 FROM schema_version WHERE version=6"
            ).fetchone():
                db.execute(
                    files(__package__).joinpath("006_report_signer.sql").read_text(),
                    prepare=False,
                )
                db.execute("INSERT INTO schema_version VALUES (6)")

    def check_private(self):
        bucket = self.settings.bucket
        # This application's bucket has no resource policy or publicly granteable ACL.
        try:
            self.objects.get_bucket_policy(Bucket=bucket)
        except ClientError as error:
            if error.response["Error"]["Code"] != "NoSuchBucketPolicy":
                raise
        else:
            raise ValueError("Use a dedicated private bucket without a bucket policy")
        grants = self.objects.get_bucket_acl(Bucket=bucket)["Grants"]
        if any(g["Grantee"]["Type"] != "CanonicalUser" for g in grants):
            raise ValueError("Private waveform bucket required")

    def initialize_bucket(self):
        try:
            self.objects.head_bucket(Bucket=self.settings.bucket)
        except ClientError as error:
            if error.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
                raise
            self.objects.create_bucket(Bucket=self.settings.bucket)
        self.check_private()

    def put(self, key: str, data: bytes, digest: str):
        try:
            self.objects.put_object(
                Bucket=self.settings.bucket,
                Key=key,
                Body=data,
                IfNoneMatch="*",
                Metadata={"sha256": digest},
            )
        except ClientError as error:
            if error.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
                raise
            self.read(key, digest)

    def read(self, key: str, digest: str) -> bytes:
        response = self.objects.get_object(Bucket=self.settings.bucket, Key=key)
        body = response["Body"]
        try:
            payload = body.read()
        finally:
            body.close()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("Original waveform checksum mismatch")
        return payload


def provision_user(db, role: str) -> tuple[uuid.UUID, str]:
    token = secrets.token_urlsafe(32)
    return create_user(db, role, token_digest(token)), token


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_user(
    db, role: str, token_hash: str | None = None, *, name: str | None = None
) -> uuid.UUID:
    user_id = uuid.uuid4()
    db.execute(
        "INSERT INTO app_user(id,role,token_hash,display_name) VALUES (%s,%s,%s,%s)",
        (user_id, role, token_hash, name),
    )
    if role == "patient":
        db.execute("INSERT INTO patient_profile VALUES (%s)", (user_id,))
    return user_id


def model_id(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
