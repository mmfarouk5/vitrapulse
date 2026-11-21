"""Expose aggregate operational metrics without per-recording labels."""

import resource
from datetime import UTC, datetime
from pathlib import Path

from vitrapulse.service.storage import Database


def exposition(db: Database) -> str:
    with db.transaction() as conn:
        row = conn.execute("""
            SELECT
              (SELECT count(*) FROM vp_recordings WHERE object_version IS NULL) AS unfinished_uploads,
              (SELECT count(*) FROM vp_jobs WHERE state = 'failed') AS failed_jobs,
              (SELECT count(*) FROM vp_jobs WHERE state = 'queued') AS queued_jobs,
              (SELECT coalesce(max(extract(epoch from (now() - queued_at))), 0)
                 FROM vp_jobs WHERE state = 'queued') AS max_queue_age_seconds,
              (SELECT coalesce(percentile_cont(0.95) WITHIN GROUP (ORDER BY extract(epoch FROM finished_at - queued_at)), 0)
                 FROM vp_jobs WHERE finished_at >= now() - interval '1 hour') AS result_p95_seconds,
              (SELECT count(*) FROM vp_deliveries WHERE delivered_at IS NULL) AS delivery_backlog,
              (SELECT count(*) FROM vp_results p JOIN vp_recordings r ON r.job_id = p.job_id
                WHERE NOT EXISTS (SELECT 1 FROM vp_reviews v WHERE v.recording_id = r.id)) AS review_backlog
            """).fetchone()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    metrics = dict(row or {})
    metrics["process_cpu_seconds_total"] = usage.ru_utime + usage.ru_stime
    cgroup = Path("/sys/fs/cgroup/memory.current")
    if cgroup.is_file():
        metrics["container_memory_bytes"] = int(cgroup.read_text().strip())
    metrics["scrape_timestamp_seconds"] = datetime.now(UTC).timestamp()
    return "".join(
        f"vitrapulse_{name} {float(value)}\n" for name, value in metrics.items()
    )
