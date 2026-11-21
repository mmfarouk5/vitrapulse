"""Private, versioned waveforms and PostgreSQL repository boundaries."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
from typing import Any, Protocol

import boto3  # type: ignore[import-untyped]
import psycopg
from botocore.exceptions import ClientError  # type: ignore[import-untyped]
from psycopg.rows import dict_row

_WAVEFORM_HEADER = {
    "format": "vp-ecg-f32le-v1",
    "sampling-rate": "100",
    "unit": "mV",
    "lead-count": "12",
    "samples-per-lead": "1000",
}


type Row = dict[str, Any]
type Connection = psycopg.Connection[Row]


@dataclass(frozen=True)
class Database:
    dsn: str

    @contextmanager
    def transaction(self) -> Iterator[Connection]:
        with psycopg.connect(self.dsn, row_factory=dict_row) as conn:
            yield conn

    def ready(self) -> None:
        with self.transaction() as conn:
            conn.execute("SELECT 1 FROM vp_outbox LIMIT 1")

    def migrate(self, *, identity: bool = False) -> None:
        path = "identity.sql" if identity else "clinical.sql"
        sql = files("vitrapulse.service").joinpath(path).read_text(encoding="utf-8")
        with self.transaction() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(593745622)")
            conn.execute(sql, prepare=False)
            if not identity:
                extension = (
                    files("vitrapulse.service")
                    .joinpath("explanation.sql")
                    .read_text(encoding="utf-8")
                )
                conn.execute(extension, prepare=False)


class Waveforms(Protocol):
    def ready(self) -> None: ...
    def put(self, key: str, payload: bytes, digest: str) -> str: ...
    def latest(self, key: str) -> str | None: ...
    def read(self, key: str, version: str, digest: str) -> bytes: ...


class S3Waveforms:
    def __init__(
        self, bucket: str, kms_key: str, *, endpoint: str | None = None
    ) -> None:
        if not bucket or not kms_key:
            raise ValueError("Private versioned storage and a KMS key are required")
        self.client = boto3.client("s3", endpoint_url=endpoint)
        self.bucket, self.kms_key = bucket, kms_key

    def ready(self) -> None:
        state = self.client.get_bucket_versioning(Bucket=self.bucket)
        access = self.client.get_public_access_block(Bucket=self.bucket)[
            "PublicAccessBlockConfiguration"
        ]
        if state.get("Status") != "Enabled" or not all(
            access.get(name)
            for name in (
                "BlockPublicAcls",
                "IgnorePublicAcls",
                "BlockPublicPolicy",
                "RestrictPublicBuckets",
            )
        ):
            raise RuntimeError("private_versioned_waveform_storage_unavailable")

    def put(self, key: str, payload: bytes, digest: str) -> str:
        import base64

        result = self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=payload,
            ContentType="application/octet-stream",
            Metadata=_WAVEFORM_HEADER,
            ServerSideEncryption="aws:kms",
            SSEKMSKeyId=self.kms_key,
            ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode(),
        )
        version = result.get("VersionId")
        if not isinstance(version, str) or version in {"", "null"}:
            raise RuntimeError("waveform_storage_version_missing")
        return version

    def latest(self, key: str) -> str | None:
        try:
            value = self.client.head_object(Bucket=self.bucket, Key=key).get(
                "VersionId"
            )
        except ClientError as error:
            if error.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
                return None
            raise
        if not isinstance(value, str) or value in {"", "null"}:
            raise RuntimeError("waveform_storage_version_missing")
        return value

    def read(self, key: str, version: str, digest: str) -> bytes:
        doc = self.client.get_object(Bucket=self.bucket, Key=key, VersionId=version)
        body = doc["Body"]
        try:
            payload: bytes = body.read(49_000)
        finally:
            body.close()
        if (
            doc.get("VersionId") != version
            or doc.get("Metadata") != _WAVEFORM_HEADER
            or len(payload) != 48_000
            or sha256(payload).hexdigest() != digest
        ):
            raise RuntimeError("waveform_checksum_or_version_mismatch")
        return payload


@dataclass(frozen=True)
class IdentityStore:
    db: Database

    def resolve(self, site: str, patient_ref: str) -> str:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT fhir_subject FROM vp_hospital_identity WHERE site = %s AND patient_ref = %s",
                (site, patient_ref),
            ).fetchone()
        if row is None or not re.fullmatch(
            r"Patient/[A-Za-z0-9.-]{1,64}", row["fhir_subject"]
        ):
            raise ValueError("hospital_identity_unavailable")
        return str(row["fhir_subject"])
