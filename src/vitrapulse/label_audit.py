"""Audit the diagnostic label policy against the PTB-XL 1.0.3 release tables."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

from vitrapulse.labels import (
    LABEL_ORDER,
    MAPPING_VERSION,
    map_labels,
    statement_targets,
)
from vitrapulse.ptbxl import RELEASE, STATEMENTS, Metadata, read_metadata

# From SHA256SUMS.txt in PTB-XL 1.0.3. A changed dictionary requires review
# even when its edits leave the aggregate target counts unchanged.
DICTIONARY_SHA256 = "ad05b0b1fcae83bb1230755ad9cfc7c96f303feddc08a4a9ad5bdc9ca63bac8f"
EXPECTED_LISTED = {
    "NORM": 9514,
    "MI": 5469,
    "ISCHEMIA": 2467,
    "STTC": 2946,
    "BBB": 2270,
    "OTHER_CD": 3213,
    "HYP": 2649,
}
DEFAULT_INDEX = (
    Path("data/processed") / f"ptbxl-{RELEASE}" / f"labels-{MAPPING_VERSION}.jsonl"
)


def write_label_audit(metadata: Metadata, output: TextIO) -> dict:
    """Write one row for each input ECG and return aggregate acceptance evidence."""
    targets = statement_targets(metadata.statements)
    listed = Counter(dict.fromkeys(LABEL_ORDER, 0))
    positives = Counter(dict.fromkeys(LABEL_ORDER, 0))
    unknown = Counter()
    exclusions = Counter()
    overlaps = 0
    for record in metadata.records.values():
        try:
            mapped = map_labels(record.scp_codes, targets)
        except ValueError as error:
            raise ValueError(
                f"Invalid scp_codes for ecg_id {record.ecg_id}: {error}"
            ) from error
        row = {
            "ecg_id": record.ecg_id,
            "split": record.split,
            "mapping_version": MAPPING_VERSION,
            **asdict(mapped),
        }
        output.write(json.dumps(row, allow_nan=False) + "\n")
        listed.update(mapped.listed_targets)
        for target, label, mask in zip(
            LABEL_ORDER, mapped.labels, mapped.mask, strict=True
        ):
            positives[target] += label * mask
        unknown.update(mapped.unknown_codes)
        if mapped.exclusion_reason:
            exclusions[mapped.exclusion_reason] += 1
        overlaps += mapped.norm_overlap

    issues = []
    if metadata.csv_sha256[STATEMENTS] != DICTIONARY_SHA256:
        issues.append(
            f"Review changed {STATEMENTS}; expected SHA-256 {DICTIONARY_SHA256}"
        )
    if unknown:
        issues.append("Review unknown SCP codes")
    checks = {
        "ECGs": (len(metadata.records), 21799),
        "ECGs with listed targets": (dict(listed), EXPECTED_LISTED),
        "no mapped diagnosis": (exclusions["no_mapped_diagnosis"], 411),
        "only unknown likelihood": (exclusions["only_unknown_likelihood"], 13),
        "NORM overlaps": (overlaps, 445),
        "usable STTC positives": (positives["STTC"], 2772),
    }
    for name, (actual, expected) in checks.items():
        if actual != expected:
            issues.append(f"{name}: expected {expected}, found {actual}")
    return {
        "release": metadata.release,
        "mapping_version": MAPPING_VERSION,
        "label_order": LABEL_ORDER,
        "csv_sha256": metadata.csv_sha256,
        "ecgs": len(metadata.records),
        "listed": listed,
        "usable_positives": positives,
        "exclusions": exclusions,
        "norm_overlaps": overlaps,
        "unknown_codes": unknown,
        "review_issues": issues,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--audit-index", default=DEFAULT_INDEX, type=Path)
    args = parser.parse_args()
    try:
        metadata = read_metadata(args.dataset_root)
        args.audit_index.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.audit_index.parent) as staging:
            candidate = Path(staging) / "labels.jsonl"
            with candidate.open("w", encoding="utf-8") as output:
                report = write_label_audit(metadata, output)
            print(json.dumps(report, indent=2))
            if report["review_issues"]:
                parser.exit(
                    1, "Label audit requires review. See review_issues in the report.\n"
                )
            candidate.replace(args.audit_index)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
