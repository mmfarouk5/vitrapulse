"""Validate and index the unmodified PTB-XL WFDB release."""

from __future__ import annotations

import ast
import csv
import json
import os
import tempfile
from argparse import ArgumentParser
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Final, TypedDict, cast

import numpy as np
import wfdb  # type: ignore[import-untyped]
from numpy.typing import NDArray

DATASET_VERSION: Final = "1.0.3"
LEAD_ORDER: Final = (
    "I",
    "II",
    "III",
    "AVR",
    "AVL",
    "AVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)
_RECORDS: Final = ((100, "lr"), (500, "hr"))
_RELEASE_CHECKSUM: Final = (
    "b7224b92b341511ec3ceb13dc6652079b2c36a06504bcb49506f157f51dc695d"
)


class PtbxlImportError(ValueError):
    """The source does not match the PTB-XL release or waveform contract."""


class SourceFile(TypedDict):
    path: str
    sha256: str


class WaveformEntry(TypedDict):
    sampling_rate_hz: int
    shape: tuple[int, ...]
    header: SourceFile
    signal: SourceFile


class EcgEntry(TypedDict):
    ecg_id: int
    patient_id: int
    strat_fold: int
    scp_codes: dict[str, float]
    waveforms: dict[str, WaveformEntry]


class ImportManifest(TypedDict):
    schema_version: int
    dataset: str
    dataset_version: str
    release_checksum_index_sha256: str
    units: str
    lead_order: tuple[str, ...]
    metadata: SourceFile
    scp_statements: SourceFile
    records: list[EcgEntry]


class ImportResult(TypedDict):
    ecg_count: int
    manifest_sha256: str


def read_waveform(record_path: Path, sampling_rate_hz: int) -> NDArray[np.float64]:
    """Read a PTB-XL record as a lead-by-sample array in millivolts."""
    if sampling_rate_hz not in (100, 500):
        raise PtbxlImportError("Expected a sample rate of 100 or 500 Hz")
    try:
        header = wfdb.rdheader(str(record_path))
    except (ValueError, TypeError, IndexError, AttributeError) as error:
        raise PtbxlImportError(f"Invalid WFDB header for {record_path.name}") from error

    lead_count = len(LEAD_ORDER)
    sample_count = sampling_rate_hz * 10
    if not isinstance(header, wfdb.Record) or header.record_name != record_path.name:
        raise PtbxlImportError(f"Invalid record name or segment for {record_path.name}")
    if (header.fs, header.n_sig, header.sig_len) != (
        sampling_rate_hz,
        lead_count,
        sample_count,
    ):
        raise PtbxlImportError(f"Invalid sample rate or shape for {record_path.name}")
    if tuple(header.sig_name or ()) != LEAD_ORDER:
        raise PtbxlImportError(f"Invalid lead order for {record_path.name}")
    if header.units != ["mV"] * lead_count:
        raise PtbxlImportError(f"Expected mV on all leads for {record_path.name}")
    if header.file_name != [f"{record_path.name}.dat"] * lead_count:
        raise PtbxlImportError(f"Invalid signal file reference for {record_path.name}")

    try:
        signal: NDArray[np.float64] | None = wfdb.rdrecord(str(record_path)).p_signal
    except (ValueError, TypeError, IndexError) as error:
        raise PtbxlImportError(
            f"Cannot decode WFDB signal for {record_path.name}"
        ) from error
    if signal is None or signal.shape != (sample_count, lead_count):
        raise PtbxlImportError(f"Invalid decoded waveform shape for {record_path.name}")
    return signal.T


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def load_import_manifest(path: Path) -> tuple[ImportManifest, str]:
    """Read the VP-05 import and fingerprint the exact bytes used."""
    contents = path.read_bytes()
    manifest = cast(ImportManifest, json.loads(contents))
    if (
        manifest["schema_version"] != 1
        or manifest["dataset"] != "PTB-XL"
        or manifest["dataset_version"] != DATASET_VERSION
        or manifest["release_checksum_index_sha256"] != _RELEASE_CHECKSUM
        or manifest["units"] != "mV"
        or tuple(manifest["lead_order"]) != LEAD_ORDER
    ):
        raise PtbxlImportError("Incompatible PTB-XL import manifest")
    return manifest, sha256(contents).hexdigest()


def verify_source_file(root: Path, source: SourceFile) -> Path:
    """Resolve a raw-relative path and check it against the import manifest."""
    root = root.resolve()
    path = (root / source["path"]).resolve()
    if not path.is_relative_to(root) or sha256_file(path) != source["sha256"]:
        raise PtbxlImportError(f"Source checksum or path mismatch for {source['path']}")
    return path


def _verify_file(root: Path, path: str, checksums: dict[str, str]) -> SourceFile:
    actual = sha256_file(root / path)
    if checksums.get(path) != actual:
        raise PtbxlImportError(f"PTB-XL release checksum mismatch for {path}")
    return {"path": path, "sha256": actual}


def _read_entries(
    root: Path, metadata: Path, checksums: dict[str, str]
) -> list[EcgEntry]:
    entries: dict[int, EcgEntry] = {}
    patient_folds: dict[int, int] = {}
    with metadata.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            ecg_id = int(row["ecg_id"])
            # PTB-XL stores integer patient IDs with a decimal suffix.
            patient_id = int(row["patient_id"].removesuffix(".0"))
            fold = int(row["strat_fold"])
            if ecg_id in entries:
                raise PtbxlImportError(f"Duplicate ECG ID {ecg_id}")
            if (
                not 1 <= fold <= 10
                or patient_folds.setdefault(patient_id, fold) != fold
            ):
                raise PtbxlImportError(
                    f"Invalid patient fold assignment at ECG {ecg_id}"
                )

            waveforms: dict[str, WaveformEntry] = {}
            for rate, suffix in _RECORDS:
                path = row[f"filename_{suffix}"]
                bucket = ecg_id // 1000 * 1000
                if path != f"records{rate}/{bucket:05d}/{ecg_id:05d}_{suffix}":
                    raise PtbxlImportError(f"Broken {rate} Hz pair at ECG {ecg_id}")
                header = _verify_file(root, f"{path}.hea", checksums)
                signal = _verify_file(root, f"{path}.dat", checksums)
                shape = read_waveform(root / path, rate).shape
                waveforms[str(rate)] = {
                    "sampling_rate_hz": rate,
                    "shape": shape,
                    "header": header,
                    "signal": signal,
                }
            entries[ecg_id] = {
                "ecg_id": ecg_id,
                "patient_id": patient_id,
                "strat_fold": fold,
                "scp_codes": ast.literal_eval(row["scp_codes"]),
                "waveforms": waveforms,
            }
    return [entries[ecg_id] for ecg_id in sorted(entries)]


def import_ptbxl(
    data_dir: Path, manifest_path: Path, *, checksum_index: Path | None = None
) -> ImportResult:
    """Verify the pinned release and atomically publish its manifest."""
    root = data_dir.resolve()
    manifest_path = manifest_path.resolve()
    if manifest_path.is_relative_to(root):
        raise PtbxlImportError("The manifest must be outside the raw dataset directory")

    index = (checksum_index or root / "SHA256SUMS.txt").read_bytes()
    if sha256(index).hexdigest() != _RELEASE_CHECKSUM:
        raise PtbxlImportError(f"Expected the PTB-XL {DATASET_VERSION} checksum index")
    checksums = {
        path: digest
        for digest, path in (
            line.split(maxsplit=1) for line in index.decode().splitlines()
        )
    }
    metadata = _verify_file(root, "ptbxl_database.csv", checksums)
    statements = _verify_file(root, "scp_statements.csv", checksums)
    entries = _read_entries(root, root / metadata["path"], checksums)
    manifest: ImportManifest = {
        "schema_version": 1,
        "dataset": "PTB-XL",
        "dataset_version": DATASET_VERSION,
        "release_checksum_index_sha256": _RELEASE_CHECKSUM,
        "units": "mV",
        "lead_order": LEAD_ORDER,
        "metadata": metadata,
        "scp_statements": statements,
        "records": entries,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=manifest_path.parent) as staging_dir:
        staged_path = Path(staging_dir) / manifest_path.name
        with staged_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
        digest = sha256_file(staged_path)
        os.replace(staged_path, manifest_path)

    return {"ecg_count": len(entries), "manifest_sha256": digest}


def main() -> None:
    """Run the PTB-XL waveform import command."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = import_ptbxl(args.data_dir, args.manifest)
    except (OSError, PtbxlImportError) as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True))
