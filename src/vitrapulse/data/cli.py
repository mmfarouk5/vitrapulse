"""Command-line entry point for PTB-XL validation and reporting."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from vitrapulse.data.materialization import (
    load_processed_dataset,
    materialize_processed_dataset,
)
from vitrapulse.data.pipeline import build_dataset
from vitrapulse.data.provenance import sha256_file
from vitrapulse.data.reporting import build_distribution_report, write_report


def build_parser() -> argparse.ArgumentParser:
    """Build the stable data-pipeline command interface."""
    parser = argparse.ArgumentParser(
        prog="vitrapulse-data",
        description="Validate PTB-XL v1.0.3 and build the seven-label report.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="PTB-XL v1.0.3 root directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/data/ptbxl_v1_0_3_distribution.json"),
        help="Aggregate JSON report path",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        help="Optional model-ready output directory under data/processed",
    )
    parser.add_argument(
        "--sampling-rate",
        type=int,
        choices=(100, 500),
        default=100,
        help="Native PTB-XL waveform rate to materialize",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing generated processed dataset",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Validate the dataset and emit aggregate, non-patient-level evidence."""
    args = build_parser().parse_args(argv)
    bundle = build_dataset(args.data_dir)
    report = build_distribution_report(bundle)
    processed_summary = None
    if args.processed_dir is not None:
        manifest = materialize_processed_dataset(
            bundle,
            data_dir=args.data_dir,
            output_dir=args.processed_dir,
            sampling_rate=args.sampling_rate,
            overwrite=args.overwrite,
        )
        processed = load_processed_dataset(args.processed_dir)
        processed_summary = {
            "root": str(args.processed_dir),
            "sampling_rate_hz": manifest["sampling_rate_hz"],
            "split_counts": {
                name: len(split) for name, split in processed.splits.items()
            },
            "signal_quality_exclusions": manifest["signal_quality_exclusions"],
            "processed_target_matrix_sha256": manifest[
                "processed_target_matrix_sha256"
            ],
            "manifest_sha256": sha256_file(args.processed_dir / "manifest.json"),
        }
        report["processed_dataset"] = processed_summary
    write_report(report, args.output)
    summary = {
        "output": str(args.output),
        "raw_ecg_count": len(bundle.records),
        "included_ecg_count": len(bundle.included),
        "excluded_ecg_count": len(bundle.excluded),
        "target_matrix_sha256": report["target_matrix_sha256"],
    }
    if processed_summary is not None:
        summary["processed_dataset"] = processed_summary
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
