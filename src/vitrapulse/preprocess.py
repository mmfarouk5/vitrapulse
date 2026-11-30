"""Build the native 100 Hz PTB-XL input matrix and its row-level audit index."""

import argparse
import csv
import errno
import hashlib
import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from vitrapulse.label_audit import DICTIONARY_SHA256
from vitrapulse.labels import (
    LABEL_ORDER,
    MAPPING_VERSION,
    map_labels,
    statement_targets,
)
from vitrapulse.logging import configure_logging
from vitrapulse.ptbxl import (
    EXPECTED_SPLITS,
    RELEASE,
    STATEMENTS,
    ECGRecord,
    Metadata,
    read_metadata,
)
from vitrapulse.signals import LEAD_ORDER, QualityFlag
from vitrapulse.waveforms import prepare_ptbxl_record

PREPROCESSING_VERSION = "v1"
DATASET_PREPROCESSING_VERSION = "v2"
DEFAULT_OUTPUT = (
    Path("data/processed")
    / f"ptbxl-{RELEASE}"
    / f"100hz-{DATASET_PREPROCESSING_VERSION}"
)
EXPECTED_LABEL_ELIGIBLE = {"train": 16947, "validation": 2132, "test": 2135}
EXPECTED_LABEL_EXCLUSIONS = {
    "no_mapped_diagnosis": 411,
    "only_unknown_likelihood": 13,
    "partially_masked_labels": 161,
}
SIGNALS = "signals.f32"
INDEX = "index.jsonl"
MANIFEST = "manifest.json"


def dataset_version(manifest: dict) -> str:
    checksums = manifest["sha256"]
    return f"ptbxl-{manifest['release']}/{checksums[INDEX]}/{checksums[SIGNALS]}"


@dataclass
class SplitCounts:
    records: int = 0
    label_eligible: int = 0
    scoring_eligible: int = 0
    supervised_eligible: int = 0
    manual_review: int = 0
    unreadable: int = 0


def _waveform(
    root: Path, record: ECGRecord
) -> tuple[NDArray[np.float32] | None, str, tuple[QualityFlag, ...]]:
    try:
        prepared = prepare_ptbxl_record(root, record)
    except FileNotFoundError:
        reason = "missing_wfdb_pair"
    # WFDB raises KeyError for an unknown encoding in the header.
    except (ValueError, EOFError, IndexError, KeyError, NotImplementedError):
        reason = "invalid_wfdb_record"
    else:
        return prepared.model_input_mv, prepared.decision, prepared.flags
    return None, "unreadable", (QualityFlag(reason, (), True),)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_dataset(
    root: Path,
    metadata: Metadata,
    directory: Path,
    log: logging.LoggerAdapter,
    verify_release: bool,
) -> dict:
    targets = statement_targets(metadata.statements)
    splits = {split: SplitCounts() for split in EXPECTED_SPLITS}
    exclusions = Counter()
    flags = Counter()
    signal_count = 0
    with (
        (directory / INDEX).open("w", encoding="utf-8", newline="\n") as index,
        (directory / SIGNALS).open("wb") as signals,
    ):
        for number, ecg_id in enumerate(sorted(metadata.records), 1):
            record = metadata.records[ecg_id]
            mapped = map_labels(record.scp_codes, targets)
            if not all(mapped.mask):
                exclusions[mapped.exclusion_reason or "partially_masked_labels"] += 1
                continue
            signal, decision, quality = _waveform(root, record)
            supervised = signal is not None
            signal_row = None
            if signal is not None:
                signal_row = signal_count
                signals.write(signal.astype("<f4", copy=False).tobytes(order="C"))
                signal_count += 1
            row = {
                "ecg_id": ecg_id,
                "patient_id": record.patient_id,
                "strat_fold": record.strat_fold,
                "split": record.split,
                "filename_lr": record.filename_lr,
                "filename_hr": record.filename_hr,
                "mapping_version": MAPPING_VERSION,
                "preprocessing_version": PREPROCESSING_VERSION,
                **asdict(mapped),
                "label_eligible": True,
                "waveform_decision": decision,
                "quality_flags": [asdict(flag) for flag in quality],
                "supervised_eligible": supervised,
                "signal_path": SIGNALS if signal is not None else None,
                "signal_row": signal_row,
            }
            index.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            counts = splits[record.split]
            counts.records += 1
            counts.label_eligible += 1
            counts.scoring_eligible += signal is not None
            counts.supervised_eligible += supervised
            counts.manual_review += decision == "manual_review"
            counts.unreadable += decision == "unreadable"
            flags.update(flag.reason for flag in quality)
            if number % 1000 == 0:
                log.info("Indexed %d of %d ECGs", number, len(metadata.records))

    source_counts = Counter(record.split for record in metadata.records.values())
    eligible = {split: counts.records for split, counts in splits.items()}
    if verify_release and (
        source_counts != EXPECTED_SPLITS
        or eligible != EXPECTED_LABEL_ELIGIBLE
        or exclusions != EXPECTED_LABEL_EXCLUSIONS
    ):
        raise ValueError(
            f"PTB-XL {RELEASE} EDA mismatch: source {dict(source_counts)}, "
            f"label-eligible {eligible}, exclusions {dict(exclusions)}"
        )
    return {
        "release": metadata.release,
        "release_counts_verified": verify_release,
        "csv_sha256": metadata.csv_sha256,
        "mapping_version": MAPPING_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "dataset_preprocessing_version": DATASET_PREPROCESSING_VERSION,
        "label_order": LABEL_ORDER,
        "signals": {
            "path": SIGNALS,
            "dtype": "<f4",
            "shape": [signal_count, len(LEAD_ORDER), 1000],
            "lead_order": LEAD_ORDER,
            "rate_hz": 100,
            "unit": "mV",
        },
        "by_split": {split: asdict(counts) for split, counts in splits.items()},
        "source_by_split": source_counts,
        "label_exclusions": exclusions,
        "waveform_flags": flags,
        "sha256": {name: _sha256(directory / name) for name in (INDEX, SIGNALS)},
    }


def _publish(candidate: Path, destination: Path, manifest: dict) -> None:
    try:
        candidate.rename(destination)
    except OSError as error:
        if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
            raise
        # A repeat or a concurrent build may have already published this version.
        same_manifest = (destination / MANIFEST).read_bytes() == (
            candidate / MANIFEST
        ).read_bytes()
        if not same_manifest or any(
            _sha256(destination / name) != digest
            for name, digest in manifest["sha256"].items()
        ):
            raise ValueError(
                "Output differs from the existing dataset; choose a new --output-dir"
            ) from error


def build_dataset(
    root: Path, destination: Path, *, verify_release: bool = True
) -> dict:
    """Publish a complete dataset, preserving any previously completed version."""
    log = logging.LoggerAdapter(
        logging.getLogger("vitrapulse.preprocess"), {"correlation_id": str(uuid4())}
    )
    start = monotonic()
    metadata = read_metadata(root)
    if verify_release and metadata.csv_sha256[STATEMENTS] != DICTIONARY_SHA256:
        raise ValueError(
            "PTB-XL 1.0.3 statement dictionary differs from the audited dictionary"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=f".{destination.name}.incomplete-", dir=destination.parent
    ) as staging:
        candidate = Path(staging) / "dataset"
        candidate.mkdir()
        manifest = _write_dataset(root, metadata, candidate, log, verify_release)
        (candidate / MANIFEST).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _publish(candidate, destination, manifest)
    log.info(
        "Completed %d ECGs in %.2fs. Splits %s. Label exclusions %s. Waveform flags %s",
        len(metadata.records),
        monotonic() - start,
        json.dumps(manifest["by_split"]),
        json.dumps(manifest["label_exclusions"]),
        json.dumps(manifest["waveform_flags"]),
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, help=f"dataset directory (default {DEFAULT_OUTPUT})"
    )
    parser.add_argument(
        "--fixture",
        action="store_true",
        help="build a synthetic fixture without release checks",
    )
    args = parser.parse_args()
    if args.fixture and args.output_dir is None:
        parser.error("--fixture requires an explicit --output-dir")
    configure_logging()
    try:
        build_dataset(
            args.dataset_root,
            args.output_dir or DEFAULT_OUTPUT,
            verify_release=not args.fixture,
        )
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
