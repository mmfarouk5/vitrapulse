-- Example: psql "$VP_DATABASE_URL" -v pilot_start=2026-01-01T00:00:00Z \
--   -v pilot_end=2026-02-01T00:00:00Z -v model_digest=... -f scripts/pilot-summary.sql
-- Run against the supervised pilot site's database at the reporting cutoff.
WITH cohort AS (
    SELECT r.id, r.created_at, r.state, r.deleted, s.signed_at AS first_release
    FROM recording r
    LEFT JOIN signed_report s ON s.recording_id = r.id AND s.version = 1
    WHERE r.created_at >= :'pilot_start'::timestamptz
      AND r.created_at < :'pilot_end'::timestamptz
      AND r.model_id = :'model_digest'
)
SELECT count(*) AS uploads,
       count(*) FILTER (WHERE state = 'failed') AS processing_failures,
       count(*) FILTER (WHERE state = 'failed')::numeric / nullif(count(*), 0) AS failure_fraction,
       count(*) FILTER (WHERE state = 'manual_review') AS manual_review,
       count(*) FILTER (WHERE state = 'paused') AS paused,
       count(*) FILTER (WHERE NOT deleted AND state IN ('queued', 'uploading')) AS processing_pending,
       count(first_release) AS released,
       count(*) FILTER (WHERE NOT deleted AND first_release IS NULL) AS release_pending,
       percentile_cont(0.50) WITHIN GROUP (ORDER BY first_release - created_at) AS median_time_to_release,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY first_release - created_at) AS p95_time_to_release
FROM cohort;
