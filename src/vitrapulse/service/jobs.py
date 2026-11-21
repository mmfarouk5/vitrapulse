"""Publish durable inference requests and commit a result before acknowledging."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
from uuid import UUID

import boto3  # type: ignore[import-untyped]
import numpy as np
from psycopg.types.json import Jsonb

from vitrapulse.data.signals import Signal, quality_flags, spectral_powers
from vitrapulse.service.observability import stage
from vitrapulse.service.storage import Database, Row, Waveforms
from vitrapulse.serving import (
    RATE,
    SHAPE,
    OnnxScorer,
    flags_at_thresholds,
    load_package,
)


@dataclass(frozen=True)
class JobMessage:
    job_id: UUID
    recording_id: UUID
    package: str
    correlation: UUID

    def encode(self) -> str:
        return json.dumps({key: str(value) for key, value in vars(self).items()})

    @classmethod
    def decode(cls, body: str) -> "JobMessage":
        doc = json.loads(body)
        if not re.fullmatch(r"[0-9a-f]{64}", doc["package"]):
            raise ValueError("invalid_package")
        return cls(
            UUID(doc["job_id"]),
            UUID(doc["recording_id"]),
            doc["package"],
            UUID(doc["correlation"]),
        )


@dataclass(frozen=True)
class Delivery:
    body: str
    receipt: str
    attempts: int


class Queue(Protocol):
    def send(self, message: JobMessage) -> None: ...
    def receive(self) -> Delivery | None: ...
    def ack(self, receipt: str) -> None: ...


class SqsQueue:
    def __init__(self, url: str, *, endpoint: str | None = None) -> None:
        self.client = boto3.client("sqs", endpoint_url=endpoint)
        self.url = url

    def send(self, message: JobMessage) -> None:
        self.client.send_message(QueueUrl=self.url, MessageBody=message.encode())

    def receive(self) -> Delivery | None:
        result = self.client.receive_message(
            QueueUrl=self.url,
            MaxNumberOfMessages=1,
            WaitTimeSeconds=10,
            MessageSystemAttributeNames=["ApproximateReceiveCount"],
        )
        rows = result.get("Messages", [])
        if not rows:
            return None
        row = rows[0]
        return Delivery(
            row["Body"],
            row["ReceiptHandle"],
            int(row["Attributes"]["ApproximateReceiveCount"]),
        )

    def ack(self, receipt: str) -> None:
        self.client.delete_message(QueueUrl=self.url, ReceiptHandle=receipt)


def message_from_row(row: Row) -> JobMessage:
    return JobMessage(
        row["job_id"], row["id"], row["release_sha256"], row["correlation_id"]
    )


def publish(db: Database, queue: Queue) -> bool:
    with db.transaction() as conn:
        row = conn.execute("""
            SELECT r.* FROM vp_outbox o JOIN vp_recordings r ON r.job_id = o.job_id
            WHERE o.published_at IS NULL ORDER BY r.created_at LIMIT 1 FOR UPDATE OF o SKIP LOCKED
            """).fetchone()
        if row is None:
            return False
        message = message_from_row(row)
        with stage("queue_publish", message.correlation, package=message.package):
            queue.send(message)
            conn.execute(
                "UPDATE vp_outbox SET published_at = now() WHERE job_id = %s",
                (message.job_id,),
            )
    return True


def read_trace(storage: Waveforms, row: Row) -> Signal:
    data = storage.read(
        row["object_key"], row["object_version"], row["waveform_sha256"]
    )
    return np.frombuffer(data, dtype="<f4").reshape(SHAPE).astype(np.float64)


@dataclass
class Packages:
    root: Path
    sessions: dict[str, OnnxScorer] = field(default_factory=dict)

    def get(self, digest: str) -> OnnxScorer:
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid_package")
        if digest not in self.sessions:
            self.sessions[digest] = OnnxScorer(load_package(self.root / digest, digest))
        return self.sessions[digest]


@dataclass(frozen=True)
class Worker:
    db: Database
    storage: Waveforms
    queue: Queue
    packages: Packages
    failed_queue: Queue
    max_attempts: int = 5
    repeat_on_all_flat: bool = False

    def _process(self, message: JobMessage) -> None:
        with (
            stage("inference", message.correlation, package=message.package),
            self.db.transaction() as conn,
        ):
            row = conn.execute(
                """
                SELECT r.*, j.state FROM vp_jobs j JOIN vp_recordings r ON r.id = j.recording_id
                WHERE j.id = %s FOR UPDATE OF j
                """,
                (message.job_id,),
            ).fetchone()
            if row is None or message_from_row(row) != message:
                raise ValueError("invalid_job_assignment")
            if row["state"] != "queued":
                return
            scorer = self.packages.get(message.package)
            waveform = read_trace(self.storage, row)
            _, high, ac = spectral_powers(waveform, RATE)
            quality = quality_flags(waveform, RATE, high, ac)
            if self.repeat_on_all_flat and "all_leads_flat" in quality:
                conn.execute(
                    """
                    UPDATE vp_jobs SET state = 'repeat_requested', finished_at = now(),
                    failure_code = 'quality_unusable' WHERE id = %s
                    """,
                    (message.job_id,),
                )
                return
            scores = scorer.scores([waveform])
            flags = flags_at_thresholds(scores, scorer.package.thresholds)
            conn.execute(
                """
                INSERT INTO vp_results (job_id, package_sha256, package_version, scores, flags, thresholds, quality, signal_rms_mv)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    message.job_id,
                    message.package,
                    scorer.package.version,
                    Jsonb(scores[0].tolist()),
                    Jsonb(flags[0].tolist()),
                    Jsonb(scorer.package.thresholds),
                    Jsonb(quality),
                    float(np.sqrt(np.mean(waveform**2))),
                ),
            )
            conn.execute(
                "UPDATE vp_jobs SET state = 'complete', finished_at = now() WHERE id = %s",
                (message.job_id,),
            )

    def once(self) -> bool:
        delivery = self.queue.receive()
        if delivery is None:
            return False
        message = JobMessage.decode(delivery.body)
        try:
            self._process(message)
        except Exception:
            if delivery.attempts < self.max_attempts:
                raise
            with self.db.transaction() as conn:
                row = conn.execute(
                    """
                    SELECT r.*, j.state FROM vp_jobs j JOIN vp_recordings r ON r.id = j.recording_id
                    WHERE j.id = %s FOR UPDATE OF j
                    """,
                    (message.job_id,),
                ).fetchone()
                if row is None or message_from_row(row) != message:
                    raise
                if row["state"] == "queued":
                    self.failed_queue.send(message)
                    conn.execute(
                        """
                        UPDATE vp_jobs SET state = 'failed', finished_at = now(),
                        failure_code = 'inference_failed' WHERE id = %s
                        """,
                        (message.job_id,),
                    )
        self.queue.ack(delivery.receipt)
        return True
