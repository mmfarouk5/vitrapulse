"""Persist and load model-ready, leakage-safe PTB-XL arrays."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from vitrapulse.data.constants import (
    EXPECTED_LEADS,
    LABEL_ORDER,
    MAPPING_VERSION,
)
from vitrapulse.data.errors import DatasetValidationError
from vitrapulse.data.pipeline import DatasetBundle
from vitrapulse.data.provenance import sha256_file
from vitrapulse.data.records import QUALITY_METADATA_FIELDS, LabeledRecord
from vitrapulse.data.reporting import target_fingerprint, target_fingerprint_records
from vitrapulse.data.signals import (
    SignalQualityConfig,
    load_signal,
    metadata_quality_flags,
)
from vitrapulse.data.split import split_name

PROCESSED_SCHEMA_VERSION = "1.0"
SPLIT_NAMES = ("train", "validation", "test")


@dataclass(frozen=True, slots=True)
class ProcessedSplit:
    """Memory-mapped arrays for one model split."""

    signals: npt.NDArray[np.float32]
    targets: npt.NDArray[np.uint8]
    target_masks: npt.NDArray[np.bool_]
    ecg_ids: npt.NDArray[np.int32]
    patient_ids: npt.NDArray[np.int32]
    quality_flags: npt.NDArray[np.bool_]

    def __len__(self) -> int:
        return int(self.signals.shape[0])


@dataclass(frozen=True, slots=True)
class ProcessedDataset:
    """Validated manifest and memory-mapped train/validation/test arrays."""

    root: Path
    manifest: dict[str, Any]
    splits: dict[str, ProcessedSplit]


def default_processed_dir(sampling_rate: int = 100) -> Path:
    """Return the stable output path for the pinned dataset contract."""
    return (
        Path("data/processed") / "ptbxl-1.0.3" / MAPPING_VERSION / f"{sampling_rate}hz"
    )


def _scan_signal_quality(
    bundle: DatasetBundle,
    *,
    data_dir: Path,
    sampling_rate: int,
) -> tuple[dict[str, list[LabeledRecord]], list[dict[str, object]]]:
    valid_by_split = {name: [] for name in SPLIT_NAMES}
    exclusions: list[dict[str, object]] = []
    records = sorted(bundle.included, key=lambda item: item.record.ecg_id)
    for index, labeled in enumerate(records):
        _, quality = load_signal(
            labeled.record,
            data_dir=data_dir,
            sampling_rate=sampling_rate,
            preprocess=False,
            require_quality=False,
        )
        name = split_name(labeled.record.strat_fold)
        if quality.passed:
            valid_by_split[name].append(labeled)
        else:
            exclusions.append(
                {
                    "ecg_id": labeled.record.ecg_id,
                    "split": name,
                    "issues": list(quality.issues),
                }
            )
        if (index + 1) % 1000 == 0 or index + 1 == len(records):
            print(
                json.dumps(
                    {
                        "event": "signal_quality_scan_progress",
                        "completed": index + 1,
                        "total": len(records),
                        "excluded": len(exclusions),
                    },
                    sort_keys=True,
                ),
                file=sys.stderr,
                flush=True,
            )
    return valid_by_split, exclusions


def _array_metadata(root: Path, path: Path) -> dict[str, object]:
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    return {
        "path": path.relative_to(root).as_posix(),
        "shape": list(array.shape),
        "dtype": array.dtype.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _write_split(
    *,
    name: str,
    records: list[LabeledRecord],
    data_dir: Path,
    output_root: Path,
    sampling_rate: int,
) -> dict[str, object]:
    split_dir = output_root / name
    split_dir.mkdir(parents=True)
    count = len(records)
    sample_count = sampling_rate * 10
    signal_shape = (count, sample_count, len(EXPECTED_LEADS))

    signals = np.lib.format.open_memmap(
        split_dir / "signals.npy", mode="w+", dtype=np.float32, shape=signal_shape
    )
    targets = np.lib.format.open_memmap(
        split_dir / "targets.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(count, len(LABEL_ORDER)),
    )
    target_masks = np.lib.format.open_memmap(
        split_dir / "target_masks.npy",
        mode="w+",
        dtype=np.bool_,
        shape=(count, len(LABEL_ORDER)),
    )
    ecg_ids = np.lib.format.open_memmap(
        split_dir / "ecg_ids.npy", mode="w+", dtype=np.int32, shape=(count,)
    )
    patient_ids = np.lib.format.open_memmap(
        split_dir / "patient_ids.npy", mode="w+", dtype=np.int32, shape=(count,)
    )
    quality_flags = np.lib.format.open_memmap(
        split_dir / "quality_flags.npy",
        mode="w+",
        dtype=np.bool_,
        shape=(count, len(QUALITY_METADATA_FIELDS)),
    )

    for index, labeled in enumerate(records):
        signal, _ = load_signal(
            labeled.record,
            data_dir=data_dir,
            sampling_rate=sampling_rate,
            preprocess=True,
            require_quality=True,
        )
        signals[index] = signal
        targets[index] = labeled.target.values
        target_masks[index] = labeled.target.mask
        ecg_ids[index] = labeled.record.ecg_id
        patient_ids[index] = labeled.record.patient_id
        observed_flags = set(metadata_quality_flags(labeled.record))
        quality_flags[index] = [
            field in observed_flags for field in QUALITY_METADATA_FIELDS
        ]
        if (index + 1) % 1000 == 0 or index + 1 == count:
            print(
                json.dumps(
                    {
                        "event": "materialize_progress",
                        "split": name,
                        "completed": index + 1,
                        "total": count,
                    },
                    sort_keys=True,
                ),
                file=sys.stderr,
                flush=True,
            )

    for array in (
        signals,
        targets,
        target_masks,
        ecg_ids,
        patient_ids,
        quality_flags,
    ):
        array.flush()
    del signals, targets, target_masks, ecg_ids, patient_ids, quality_flags

    filenames = (
        "signals.npy",
        "targets.npy",
        "target_masks.npy",
        "ecg_ids.npy",
        "patient_ids.npy",
        "quality_flags.npy",
    )
    return {
        "count": count,
        "files": {
            filename.removesuffix(".npy"): _array_metadata(
                output_root, split_dir / filename
            )
            for filename in filenames
        },
    }


def materialize_processed_dataset(
    bundle: DatasetBundle,
    *,
    data_dir: Path,
    output_dir: Path,
    sampling_rate: int = 100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Atomically write model-ready split arrays and their integrity manifest."""
    if sampling_rate not in {100, 500}:
        raise DatasetValidationError("Sampling rate must be 100 or 500 Hz")
    output_dir = output_dir.resolve()
    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Processed dataset already exists: {output_dir}; use --overwrite"
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=str(output_dir.parent))
    )
    try:
        valid_by_split, signal_exclusions = _scan_signal_quality(
            bundle, data_dir=data_dir, sampling_rate=sampling_rate
        )
        split_metadata = {
            name: _write_split(
                name=name,
                records=valid_by_split[name],
                data_dir=data_dir,
                output_root=staging,
                sampling_rate=sampling_rate,
            )
            for name in SPLIT_NAMES
        }
        processed_records = tuple(
            labeled for name in SPLIT_NAMES for labeled in valid_by_split[name]
        )
        issue_counts = Counter(
            issue for exclusion in signal_exclusions for issue in exclusion["issues"]
        )
        manifest: dict[str, Any] = {
            "schema_version": PROCESSED_SCHEMA_VERSION,
            "dataset_provenance": bundle.provenance,
            "mapping_version": MAPPING_VERSION,
            "source_target_matrix_sha256": target_fingerprint(bundle),
            "processed_target_matrix_sha256": target_fingerprint_records(
                processed_records
            ),
            "source_included_ecg_count": len(bundle.included),
            "processed_ecg_count": len(processed_records),
            "signal_quality_exclusions": {
                "count": len(signal_exclusions),
                "issue_counts": dict(sorted(issue_counts.items())),
                "records": signal_exclusions,
            },
            "sampling_rate_hz": sampling_rate,
            "duration_seconds": 10,
            "lead_order": list(EXPECTED_LEADS),
            "label_order": list(LABEL_ORDER),
            "quality_flag_order": list(QUALITY_METADATA_FIELDS),
            "preprocessing": {
                "dtype": "float32",
                "operation": "per-record per-lead median centering",
                "amplitude_unit": "mV",
                "resampling": "none; load the native PTB-XL rate",
            },
            "signal_quality_config": asdict(
                SignalQualityConfig(sampling_rate=sampling_rate)
            ),
            "splits": split_metadata,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if output_dir.exists():
            backup = output_dir.with_name(
                f".{output_dir.name}.backup-{uuid.uuid4().hex}"
            )
            output_dir.replace(backup)
            try:
                staging.replace(output_dir)
            except Exception:
                backup.replace(output_dir)
                raise
            shutil.rmtree(backup)
        else:
            staging.replace(output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def _safe_manifest_path(root: Path, relative_path: str) -> Path:
    candidate = (root / relative_path).resolve()
    if not candidate.is_relative_to(root):
        raise DatasetValidationError("Processed array path escapes dataset root")
    return candidate


def _load_array(
    root: Path,
    metadata: dict[str, Any],
    *,
    verify_hash: bool,
) -> npt.NDArray[Any]:
    path = _safe_manifest_path(root, str(metadata["path"]))
    if not path.is_file():
        raise DatasetValidationError(f"Missing processed array: {path}")
    if verify_hash and sha256_file(path) != metadata["sha256"]:
        raise DatasetValidationError(f"Processed array checksum mismatch: {path}")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(array.shape) != metadata["shape"]:
        raise DatasetValidationError(f"Processed array shape mismatch: {path}")
    if array.dtype.name != metadata["dtype"]:
        raise DatasetValidationError(f"Processed array dtype mismatch: {path}")
    return array


def load_processed_dataset(
    root: Path,
    *,
    verify_hashes: bool = False,
) -> ProcessedDataset:
    """Load and validate memory-mapped arrays for VP-02 modeling."""
    root = root.resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise DatasetValidationError(f"Missing processed manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != PROCESSED_SCHEMA_VERSION:
        raise DatasetValidationError("Unsupported processed schema version")
    if tuple(manifest.get("label_order", ())) != LABEL_ORDER:
        raise DatasetValidationError("Processed target order does not match contract")
    if tuple(manifest.get("lead_order", ())) != EXPECTED_LEADS:
        raise DatasetValidationError("Processed lead order does not match contract")

    splits: dict[str, ProcessedSplit] = {}
    for name in SPLIT_NAMES:
        split_metadata = manifest["splits"][name]
        files = split_metadata["files"]
        split = ProcessedSplit(
            signals=_load_array(root, files["signals"], verify_hash=verify_hashes),
            targets=_load_array(root, files["targets"], verify_hash=verify_hashes),
            target_masks=_load_array(
                root, files["target_masks"], verify_hash=verify_hashes
            ),
            ecg_ids=_load_array(root, files["ecg_ids"], verify_hash=verify_hashes),
            patient_ids=_load_array(
                root, files["patient_ids"], verify_hash=verify_hashes
            ),
            quality_flags=_load_array(
                root, files["quality_flags"], verify_hash=verify_hashes
            ),
        )
        expected_count = int(split_metadata["count"])
        if any(
            array.shape[0] != expected_count
            for array in (
                split.signals,
                split.targets,
                split.target_masks,
                split.ecg_ids,
                split.patient_ids,
                split.quality_flags,
            )
        ):
            raise DatasetValidationError(f"Misaligned processed arrays in {name}")
        splits[name] = split

    patient_sets = {
        name: set(split.patient_ids.tolist()) for name, split in splits.items()
    }
    for left_index, left_name in enumerate(SPLIT_NAMES):
        for right_name in SPLIT_NAMES[left_index + 1 :]:
            overlap = patient_sets[left_name] & patient_sets[right_name]
            if overlap:
                raise DatasetValidationError(
                    f"Processed patient leakage between {left_name} and {right_name}"
                )
    return ProcessedDataset(root=root, manifest=manifest, splits=splits)
