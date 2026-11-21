"""Run a bounded capacity rehearsal or validate an isolated database restore."""

import json
import os
import subprocess
import time
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx
import numpy as np
from psycopg.conninfo import conninfo_to_dict

from vitrapulse.data.artifacts import json_bytes, publish_artifact
from vitrapulse.data.ptbxl import sha256_file
from vitrapulse.service.config import required
from vitrapulse.service.intake import RecordingInput
from vitrapulse.service.storage import Database, Row, S3Waveforms, Waveforms


def capacity(
    client: httpx.Client,
    samples: list[RecordingInput],
    *,
    concurrency: int,
    timeout: float,
    hardware: str,
    cost_per_hour: float,
) -> Row:
    if (
        not samples
        or concurrency < 1
        or not np.isfinite(timeout)
        or timeout <= 0
        or not hardware.strip()
        or not np.isfinite(cost_per_hour)
        or cost_per_hour < 0
    ):
        raise ValueError("Workload and benchmark settings are invalid")

    def run(sample: RecordingInput) -> tuple[float | None, float | None, str]:
        started = time.monotonic()
        try:
            response = client.post(
                "/recordings",
                json=sample.model_dump(mode="json"),
                headers={"Idempotency-Key": str(uuid4())},
            )
            if response.status_code != 202:
                return None, None, "intake_rejected"
            accepted = time.monotonic() - started
            path = response.json()["status_url"]
            if (
                not isinstance(path, str)
                or not path.startswith("/jobs/")
                or "/" in path[len("/jobs/") :]
            ):
                return accepted, None, "invalid_status_url"
            while time.monotonic() - started < timeout:
                status = client.get(path)
                status.raise_for_status()
                state = status.json()["state"]
                if state == "complete":
                    return accepted, time.monotonic() - started, "complete"
                if state in {"failed", "repeat_requested"}:
                    return accepted, None, "processing_rejected"
                time.sleep(0.25)
        except httpx.HTTPError:
            return None, None, "service_unavailable"
        return accepted, None, "timeout"

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(run, samples))
    elapsed = time.monotonic() - started

    def percentiles(values: list[float]) -> Row:
        return (
            dict(
                zip(
                    ("p50", "p95", "p99"),
                    np.percentile(values, [50, 95, 99]).tolist(),
                    strict=True,
                )
            )
            if values
            else {}
        )

    times = [result for _, result, _ in rows if result is not None]
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "hardware": hardware,
        "concurrency": concurrency,
        "count": len(rows),
        "duration_seconds": elapsed,
        "throughput_ecgs_per_second": len(times) / elapsed,
        "estimated_cost_per_1k_ecgs": cost_per_hour
        * elapsed
        * 1000
        / (3600 * len(times))
        if times
        else None,
        "intake_seconds": percentiles([ack for ack, _, _ in rows if ack is not None]),
        "result_seconds": percentiles(times),
        "outcomes": {
            code: sum(row[2] == code for row in rows)
            for code in sorted({row[2] for row in rows})
        },
    }


def verify_restore(
    db: Database, storage: Waveforms, recording: UUID, expected: str
) -> Row:
    with db.transaction() as conn:
        row = conn.execute(
            """
            SELECT r.object_key, r.object_version, r.waveform_sha256, r.release_sha256,
                   v.id AS review_id, v.version AS review_version, v.signed_at, d.delivered_at,
                   d.receipt IS NOT NULL AS delivered, p.saved_at
            FROM vp_recordings r JOIN vp_results p ON p.job_id = r.job_id
            JOIN vp_reviews v ON v.recording_id = r.id JOIN vp_deliveries d ON d.review_id = v.id
            WHERE r.id = %s ORDER BY v.version DESC LIMIT 1
            """,
            (recording,),
        ).fetchone()
    if row is None or row["waveform_sha256"] != expected:
        raise ValueError("Expected signed recording is absent or its checksum differs")
    payload = storage.read(row["object_key"], row["object_version"], expected)
    if sha256(payload).hexdigest() != expected:
        raise ValueError("Restored object does not match the original checksum")
    return {
        "waveform_sha256": expected,
        "object_version": row["object_version"],
        "package_sha256": row["release_sha256"],
        "review_version": row["review_version"],
        "receipt_restored": row["delivered"],
    }


def restore(backup: Path, dsn: str, *, executable: str = "pg_restore") -> float:
    if not str(conninfo_to_dict(dsn).get("dbname", "")).startswith("vp_restore_"):
        raise ValueError("Restore requires a disposable database named vp_restore_*")
    with Database(dsn).transaction() as conn:
        row = conn.execute("""
            SELECT count(*) AS objects FROM pg_catalog.pg_tables
            WHERE schemaname NOT IN ('pg_catalog','information_schema')
            """).fetchone()
        if row is None or row["objects"] != 0:
            raise ValueError("Restore destination must be empty")
    started = time.monotonic()
    # libpq reads connection details from PGDATABASE. Keep credentials out of arguments and output.
    result = subprocess.run(
        [
            executable,
            "--single-transaction",
            "--exit-on-error",
            "--no-owner",
            "--no-privileges",
            "--dbname",
            dsn_redacted(dsn),
            str(backup),
        ],
        env=os.environ | {"PGPASSWORD": str(conninfo_to_dict(dsn).get("password", ""))},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode:
        raise RuntimeError("pg_restore failed on the disposable database")
    return time.monotonic() - started


def dsn_redacted(dsn: str) -> str:
    from psycopg.conninfo import make_conninfo

    values = conninfo_to_dict(dsn)
    values.pop("password", None)
    return make_conninfo("", **values)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    load = commands.add_parser("capacity")
    load.add_argument("--url", required=True)
    load.add_argument("--workload", type=Path, required=True)
    load.add_argument("--concurrency", type=int, required=True)
    load.add_argument("--timeout", type=float, default=120)
    load.add_argument("--hardware", required=True)
    load.add_argument("--cost-per-hour", type=float, required=True)
    verify = commands.add_parser("restore")
    verify.add_argument("--backup", type=Path, required=True)
    verify.add_argument("--recording", type=UUID, required=True)
    verify.add_argument("--waveform-sha256", required=True)
    for command in commands.choices.values():
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "capacity":
        if urlsplit(args.url).scheme != "https":
            parser.error("Capacity rehearsal requires a staging HTTPS URL")
        raw = json.loads(args.workload.read_bytes())
        samples = [RecordingInput.model_validate(row) for row in raw]
        with httpx.Client(
            base_url=args.url,
            headers={"Authorization": "Bearer " + required("VP_STAGING_TEST_TOKEN")},
            timeout=min(20, args.timeout),
        ) as client:
            report = capacity(
                client,
                samples,
                concurrency=args.concurrency,
                timeout=args.timeout,
                hardware=args.hardware,
                cost_per_hour=args.cost_per_hour,
            )
        report["workload_sha256"] = sha256(args.workload.read_bytes()).hexdigest()
    else:
        dsn = required("VP_RESTORE_DATABASE_DSN")
        started = time.monotonic()
        elapsed = restore(args.backup, dsn)
        storage = S3Waveforms(
            required("VP_WAVEFORM_BUCKET"), required("VP_WAVEFORM_KMS_KEY")
        )
        report = verify_restore(
            Database(dsn), storage, args.recording, args.waveform_sha256
        )
        report.update(
            {
                "database_restore_seconds": elapsed,
                "verified_recovery_seconds": time.monotonic() - started,
                "backup_sha256": sha256_file(args.backup),
            }
        )
    publish_artifact(args.output, {f"{args.action}.json": json_bytes(report)})
