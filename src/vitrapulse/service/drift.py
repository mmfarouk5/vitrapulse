"""Detect input shifts and evaluate model-versioned signed evidence."""

import json
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vitrapulse.data.artifacts import json_bytes, publish_artifact
from vitrapulse.labels.mapping import LABEL_ORDER
from vitrapulse.service.storage import Database, Row


def population_shift(
    reference: NDArray[np.float64],
    incoming: NDArray[np.float64],
    edges: NDArray[np.float64],
) -> float:
    if (
        reference.ndim != 1
        or incoming.ndim != 1
        or edges.ndim != 1
        or not np.isfinite(reference).all()
        or not np.isfinite(incoming).all()
        or len(edges) < 2
        or not (np.diff(edges) > 0).all()
        or not len(reference)
        or not len(incoming)
    ):
        raise ValueError("Expected nonempty finite samples and ordered bin edges")
    # Infinite terminal bins keep out-of-range values visible.
    limits = np.r_[-np.inf, edges[1:-1], np.inf]
    before, _ = np.histogram(reference, bins=limits)
    after, _ = np.histogram(incoming, bins=limits)
    left = (before + 0.5) / (len(reference) + 0.5 * len(before))
    right = (after + 0.5) / (len(incoming) + 0.5 * len(after))
    return float(np.sum((right - left) * np.log(right / left)))


def drift_report(reference: Row, observed: Row, *, limit: float, minimum: int) -> Row:
    if (
        reference["package_sha256"] != observed["package_sha256"]
        or limit <= 0
        or minimum < 1
    ):
        raise ValueError(
            "A matching package reference and valid drift policy are required"
        )
    results = []
    for group, signals in observed["groups"].items():
        baseline = reference["groups"].get(group, {})
        for metric, sample in signals.items():
            historical = baseline.get(metric)
            supported = (
                historical is not None
                and min(len(historical["values"]), len(sample)) >= minimum
            )
            shift = (
                population_shift(
                    np.asarray(historical["values"]),
                    np.asarray(sample),
                    np.asarray(historical["edges"]),
                )
                if supported
                else None
            )
            results.append(
                {
                    "group": group,
                    "metric": metric,
                    "count": len(sample),
                    "psi": shift,
                    "state": "investigate"
                    if shift is not None and shift >= limit
                    else "stable"
                    if supported
                    else "insufficient_reference",
                }
            )
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "package_sha256": reference["package_sha256"],
        "reference_version": reference["version"],
        "checks": results,
    }


def signed_performance(rows: list[Row]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[Row]] = {}
    for row in rows:
        grouped.setdefault((row["site"], row["package_sha256"]), []).append(row)
    reports = []
    for (site, package), observations in grouped.items():
        by_class = {}
        for i, label in enumerate(LABEL_ORDER):
            known, positives, negatives, tp, tn, uncertain = 0, 0, 0, 0, 0, 0
            for row in observations:
                if row["findings"] is None:
                    continue
                finding = row["findings"][i]
                if finding["label"] != label:
                    raise ValueError(
                        "Signed findings are not in the package class order"
                    )
                if finding["uncertainty"] or finding["decision"] == "indeterminate":
                    uncertain += 1
                    continue
                known += 1
                positive = finding["decision"] == "present"
                flag = bool(row["flags"][i])
                positives += positive
                negatives += not positive
                tp += positive and flag
                tn += not positive and not flag
            by_class[label] = {
                "known": known,
                "positives": positives,
                "negatives": negatives,
                "uncertain": uncertain,
                "sensitivity": tp / positives if positives else None,
                "specificity": tn / negatives if negatives else None,
                "coverage": known / len(observations),
            }
        delays = [
            (row["signed_at"] - row["saved_at"]).total_seconds()
            for row in observations
            if row["signed_at"] is not None
        ]
        reports.append(
            {
                "site": site,
                "package_sha256": package,
                "prediction_count": len(observations),
                "signed_count": len(delays),
                "median_label_delay_seconds": float(np.median(delays))
                if delays
                else None,
                "classes": by_class,
            }
        )
    return {"groups": reports}


def read_signed(db: Database, start: datetime) -> list[Row]:
    with db.transaction() as conn:
        return conn.execute(
            """
            SELECT r.site, p.package_sha256, p.flags, p.saved_at, v.findings, v.signed_at
            FROM vp_results p JOIN vp_recordings r ON p.job_id = r.job_id
            LEFT JOIN LATERAL (
                SELECT findings, signed_at FROM vp_reviews WHERE recording_id = r.id ORDER BY version DESC LIMIT 1
            ) v ON true WHERE p.saved_at >= %s
            """,
            (start,),
        ).fetchall()


def reviewed_snapshot(
    db: Database, start: datetime, approval: str, version: str
) -> list[Row]:
    if not approval.strip() or not version.strip():
        raise ValueError("An approved versioned snapshot is required")
    with db.transaction() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        return conn.execute(
            """
            SELECT r.id AS recording_id, r.waveform_sha256, r.object_version, p.package_sha256,
                   v.id AS review_id, v.version AS review_version, v.findings
            FROM vp_results p JOIN vp_recordings r ON p.job_id = r.job_id
            JOIN LATERAL (
                SELECT id, version, findings FROM vp_reviews WHERE recording_id = r.id ORDER BY version DESC LIMIT 1
            ) v ON true WHERE p.saved_at >= %s ORDER BY r.id
            """,
            (start,),
        ).fetchall()


def summarize_records(rows: list[Row]) -> dict[str, Row]:
    groups: dict[str, Row] = {}
    for row in rows:
        group = json.dumps([row["site"], row["device"]], separators=(",", ":"))
        mapped = groups.setdefault(
            group,
            {"score_" + name: [] for name in LABEL_ORDER}
            | {"quality_flag_count": [], "signal_rms_mv": []},
        )
        for i, label in enumerate(LABEL_ORDER):
            mapped["score_" + label].append(row["scores"][i])
        mapped["quality_flag_count"].append(len(row["quality"]))
        mapped["signal_rms_mv"].append(row["signal_rms_mv"])
    return groups


def read_observed(db: Database, start: datetime, package: str) -> Row:
    with db.transaction() as conn:
        rows = conn.execute(
            """
            SELECT r.site, r.device, p.scores, p.quality, p.signal_rms_mv
            FROM vp_results p JOIN vp_recordings r ON p.job_id = r.job_id
            WHERE p.package_sha256 = %s AND p.saved_at >= %s
            """,
            (package, start),
        ).fetchall()
    return {"package_sha256": package, "groups": summarize_records(rows)}


def review_samples(db: Database, start: datetime, per_reason: int) -> list[Row]:
    if per_reason < 1:
        raise ValueError("Sample size must be positive")
    with db.transaction() as conn:
        return conn.execute(
            """
            WITH candidates AS (
                SELECT r.id AS recording_id, p.package_sha256, x.reason,
                       row_number() OVER (PARTITION BY x.reason ORDER BY md5(r.id::text)) AS priority
                FROM vp_recordings r JOIN vp_results p ON p.job_id = r.job_id
                LEFT JOIN LATERAL (
                    SELECT findings FROM vp_reviews WHERE recording_id = r.id ORDER BY version DESC LIMIT 1
                ) v ON true
                CROSS JOIN LATERAL (
                    SELECT 'unflagged' AS reason WHERE NOT p.flags @> '[true]'::jsonb
                    UNION ALL
                    SELECT 'uncertain' WHERE EXISTS (
                        SELECT 1 FROM jsonb_array_elements(v.findings) f
                        WHERE f->>'uncertainty' = 'true' OR f->>'decision' = 'indeterminate'
                    )
                    UNION ALL
                    SELECT 'disputed' WHERE EXISTS (
                        SELECT 1 FROM jsonb_array_elements(v.findings) WITH ORDINALITY AS f(value, i)
                        WHERE f.value->>'decision' IN ('present', 'absent')
                          AND (f.value->>'decision' = 'present') <>
                              ((p.flags->>(f.i::int - 1))::boolean)
                    )
                ) x
                WHERE p.saved_at >= %s
            )
            SELECT recording_id::text, package_sha256, reason
            FROM candidates WHERE priority <= %s ORDER BY reason, priority
            """,
            (start, per_reason),
        ).fetchall()


def main() -> None:
    from vitrapulse.service.config import required

    parser = ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    drift = action.add_parser("drift")
    drift.add_argument("--reference", type=Path, required=True)
    drift.add_argument("--observed", type=Path, required=True)
    drift.add_argument("--min-count", type=int, required=True)
    drift.add_argument("--limit", type=float, required=True)
    for name in ("signed", "snapshot", "observed", "sample-reviews"):
        command = action.add_parser(name)
        command.add_argument("--since", type=datetime.fromisoformat, required=True)
        if name == "observed":
            command.add_argument("--package-sha256", required=True)
        if name == "sample-reviews":
            command.add_argument("--per-reason", type=int, required=True)
        if name == "snapshot":
            command.add_argument("--approval", required=True)
            command.add_argument("--version", required=True)
    for command in action.choices.values():
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "drift":
        report = drift_report(
            json.loads(args.reference.read_bytes()),
            json.loads(args.observed.read_bytes()),
            limit=args.limit,
            minimum=args.min_count,
        )
    else:
        if args.since.tzinfo is None:
            parser.error("--since requires a timezone offset")
        db = Database(required("VP_MONITORING_DATABASE_DSN"))
        if args.action == "observed":
            report = read_observed(db, args.since, args.package_sha256)
        elif args.action == "sample-reviews":
            report = {"samples": review_samples(db, args.since, args.per_reason)}
        elif args.action == "signed":
            report = signed_performance(read_signed(db, args.since))
        else:
            records = reviewed_snapshot(db, args.since, args.approval, args.version)
            report = {
                "approved_version": args.version,
                "approval": args.approval,
                "records": [
                    {
                        **record,
                        "recording_id": str(record["recording_id"]),
                        "review_id": str(record["review_id"]),
                    }
                    for record in records
                ],
            }
    publish_artifact(args.output, {f"{args.action}.json": json_bytes(report)})
