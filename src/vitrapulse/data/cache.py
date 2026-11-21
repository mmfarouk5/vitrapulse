"""Materialize an immutable, portable cache of the existing PTB-XL variants."""

import json
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import numpy as np
from numpy.typing import NDArray

from vitrapulse.data.artifacts import json_bytes
from vitrapulse.data.preprocessing import (
    RATES,
    VARIANTS,
    PreprocessedDataset,
    Variant,
    build_preprocessing,
    load_preprocessing,
)
from vitrapulse.data.ptbxl import LEAD_ORDER, import_ptbxl, sha256_file
from vitrapulse.data.signals import Normalization
from vitrapulse.data.targets import FOLDS, Split, build_targets
from vitrapulse.data.workers import DEFAULT_WORKERS
from vitrapulse.labels.mapping import LABEL_ORDER, MAPPING_VERSION
from vitrapulse.logging import Progress, configure_logging, operation

_MANIFEST = "cache.json"
_ARRAYS = ("signals", "targets", "mask", "patient_ids", "ecg_ids")


@dataclass(frozen=True)
class CachedSplit:
    signals: NDArray[np.float32]
    targets: NDArray[np.uint8]
    mask: NDArray[np.bool_]
    patient_ids: NDArray[np.int64]
    ecg_ids: NDArray[np.int64]


@dataclass(frozen=True)
class Cache:
    directory: Path
    rate: int
    variant: Variant
    normalization: Normalization
    manifest_sha256: str
    preprocessing_sha256: str
    target_manifest_sha256: str
    import_sha256: str
    file_hashes: dict[str, str]

    def split(self, split: Split) -> CachedSplit:
        if split not in FOLDS:
            raise ValueError("Unknown dataset split")
        paths = [self.directory / f"{split}-{name}.npy" for name in _ARRAYS]
        for path in paths:
            if sha256_file(path) != self.file_hashes[path.name]:
                raise ValueError(f"Cache checksum mismatch for {path.name}")
        x, y, mask, patients, ids = [
            np.load(path, mmap_mode="r", allow_pickle=False) for path in paths
        ]
        n = len(ids)
        expected = (
            ((n, 12, self.rate * 10), np.float32),
            ((n, len(LABEL_ORDER)), np.uint8),
            ((n, len(LABEL_ORDER)), np.bool_),
            ((n,), np.int64),
            ((n,), np.int64),
        )
        if (
            any(
                a.shape != shape or a.dtype != dtype
                for a, (shape, dtype) in zip(
                    (x, y, mask, patients, ids), expected, strict=True
                )
            )
            or len(np.unique(ids)) != n
            or (y > 1).any()
        ):
            raise ValueError(f"Invalid cache arrays for {split}")
        return CachedSplit(x, y, mask, patients, ids)


def load_cache(directory: Path) -> Cache:
    path = directory / _MANIFEST
    doc = json.loads(path.read_bytes())
    if (
        doc["version"] != 1
        or tuple(doc["class_order"]) != LABEL_ORDER
        or tuple(doc["lead_order"]) != LEAD_ORDER
        or doc["rate"] not in RATES
        or doc["variant"] not in VARIANTS
        or doc["normalization_fit_split"] != "train"
        or doc["mapping_version"] != MAPPING_VERSION
        or set(doc["files"]) != {f"{s}-{a}.npy" for s in FOLDS for a in _ARRAYS}
    ):
        raise ValueError("Incompatible waveform cache")
    fit = Normalization(**doc["normalization"])
    for values in (fit.mean_mv, fit.std_mv, fit.scale_mv):
        if len(values) != len(LEAD_ORDER) or not np.isfinite(values).all():
            raise ValueError("Invalid cache normalization")
    if any(value <= 0 for value in fit.scale_mv):
        raise ValueError("Invalid cache normalization scale")
    return Cache(
        directory,
        doc["rate"],
        doc["variant"],
        fit,
        sha256_file(path),
        doc["preprocessing_sha256"],
        doc["target_manifest_sha256"],
        doc["import_sha256"],
        doc["files"],
    )


def _write_split(
    stage: Path, dataset: PreprocessedDataset, split: Split, rate: int, variant: Variant
) -> None:
    ids = dataset.eligible_ids(split, variant)
    signals = np.lib.format.open_memmap(
        stage / f"{split}-signals.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(ids), len(LEAD_ORDER), rate * 10),
    )
    progress = Progress(f"ptbxl.cache.{split}", len(ids))
    for row, ecg_id in enumerate(ids):
        signals[row] = dataset.waveform(ecg_id, rate, variant)
        progress.update(row + 1)
    signals.flush()
    targets = [dataset.targets[ecg_id] for ecg_id in ids]
    arrays = {
        "targets": np.asarray(
            [target["values"] for target in targets], dtype=np.uint8
        ).reshape(-1, len(LABEL_ORDER)),
        "mask": np.asarray(
            [target["mask"] for target in targets], dtype=np.bool_
        ).reshape(-1, len(LABEL_ORDER)),
        "patient_ids": np.asarray(
            [dataset.entries[ecg_id]["patient_id"] for ecg_id in ids], dtype=np.int64
        ),
        "ecg_ids": np.asarray(ids, dtype=np.int64),
    }
    for name, array in arrays.items():
        np.save(stage / f"{split}-{name}.npy", array, allow_pickle=False)


@operation("ptbxl.cache.materialize")
def materialize(
    dataset: PreprocessedDataset,
    directory: Path,
    *,
    rate: int,
    variant: Variant,
    import_sha256: str,
    target_manifest_sha256: str,
) -> str:
    directory = directory.resolve()
    if directory.is_relative_to(dataset.data_dir.resolve()):
        raise ValueError("Cache must be outside the raw dataset directory")
    if rate not in RATES or variant not in VARIANTS:
        raise ValueError("Unsupported cache rate or variant")
    directory.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "version": 1,
        "rate": rate,
        "variant": variant,
        "class_order": LABEL_ORDER,
        "lead_order": LEAD_ORDER,
        "normalization": asdict(dataset.normalization[str(rate)][variant]),
        "normalization_fit_split": "train",
        "import_sha256": import_sha256,
        "target_manifest_sha256": target_manifest_sha256,
        "mapping_version": MAPPING_VERSION,
        "preprocessing_sha256": dataset.manifest_sha256,
    }

    def verify_existing() -> str:
        cache = load_cache(directory)
        doc = json.loads((directory / _MANIFEST).read_bytes())
        doc.pop("files")
        if json_bytes(doc) != json_bytes(metadata):
            raise ValueError("Cache inputs changed; use a new version directory")
        for split in FOLDS:
            cache.split(split)
        return cache.manifest_sha256

    if directory.exists():
        return verify_existing()
    patients: set[int] = set()
    for split in FOLDS:
        members = {
            dataset.entries[i]["patient_id"]
            for i in dataset.eligible_ids(split, variant)
        }
        if patients & members:
            raise ValueError("Patient overlap between cache splits")
        patients.update(members)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        stage = Path(temporary) / "cache"
        stage.mkdir()
        for split in FOLDS:
            with operation(f"ptbxl.cache.{split}"):
                _write_split(stage, dataset, split, rate, variant)
        files = {item.name: sha256_file(item) for item in sorted(stage.iterdir())}
        (stage / _MANIFEST).write_bytes(json_bytes({**metadata, "files": files}))
        try:
            stage.rename(directory)
        except OSError:
            if not directory.is_dir():
                raise
            return verify_existing()
    return sha256_file(directory / _MANIFEST)


@operation("ptbxl.cache")
def build_cache(
    raw: Path,
    output: Path,
    rate: int,
    variant: Variant,
    *,
    checksum_index: Path | None = None,
    workers: int = 1,
) -> str:
    if workers < 1:
        raise ValueError("Workers must be positive")
    source = output / "manifest-v1.json"
    targets = output / MAPPING_VERSION / "targets-v1"
    preprocessing = output / MAPPING_VERSION / "preprocessing-v1"
    if not source.exists():
        with operation("ptbxl.import"):
            import_ptbxl(raw, source, checksum_index=checksum_index, workers=workers)
    if not (targets / "manifest.json").exists():
        with operation("ptbxl.targets"):
            build_targets(raw, source, targets)
    if not (preprocessing / "manifest.json").exists():
        with operation("ptbxl.preprocessing"):
            build_preprocessing(raw, source, targets, preprocessing, workers=workers)
    dataset = load_preprocessing(raw, source, targets, preprocessing)
    return materialize(
        dataset,
        output / MAPPING_VERSION / f"{rate}hz-{variant}-v1",
        rate=rate,
        variant=variant,
        import_sha256=sha256_file(source),
        target_manifest_sha256=sha256_file(targets / "manifest.json"),
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/ptbxl-1.0.3")
    )
    parser.add_argument("--checksum-index", type=Path)
    parser.add_argument("--rate", type=int, choices=RATES, default=100)
    parser.add_argument("--variant", choices=VARIANTS, default="raw")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    configure_logging()
    try:
        digest = build_cache(
            args.raw,
            args.output,
            args.rate,
            cast(Variant, args.variant),
            checksum_index=args.checksum_index,
            workers=args.workers,
        )
    except (OSError, ValueError, KeyError, TypeError):
        raise SystemExit(1) from None
    print(json.dumps({"cache_sha256": digest}))
