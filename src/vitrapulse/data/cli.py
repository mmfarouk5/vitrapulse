"""Command-line entry point for PTB-XL validation and reporting."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from vitrapulse.data.pipeline import build_dataset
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Validate the dataset and emit aggregate, non-patient-level evidence."""
    args = build_parser().parse_args(argv)
    bundle = build_dataset(args.data_dir)
    report = build_distribution_report(bundle)
    write_report(report, args.output)
    summary = {
        "output": str(args.output),
        "raw_ecg_count": len(bundle.records),
        "included_ecg_count": len(bundle.included),
        "excluded_ecg_count": len(bundle.excluded),
        "target_matrix_sha256": report["target_matrix_sha256"],
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
