"""Validate and index the unmodified PTB-XL WFDB release."""

from __future__ import annotations

import ast
import csv
import json
import os
import tempfile
from argparse import ArgumentParser
from collections.abc import Iterator
from functools import partial
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Final, TypedDict, cast

import numpy as np
import wfdb  # type: ignore[import-untyped]
from numpy.typing import NDArray

from vitrapulse.data.workers import DEFAULT_WORKERS, ordered_map
from vitrapulse.logging import Progress, configure_logging, operation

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


class _SignalChecksumMismatch(PtbxlImportError):
    """A WFDB signal file differs from its expected contents."""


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


def read_waveform(
    record_path: Path, sampling_rate_hz: int, *, signal_sha256: str | None = None
) -> NDArray[np.float64]:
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

    signal_path = record_path.parent / f"{record_path.name}.dat"
    # PTB-XL stores one interleaved format-16 stream with no offsets or skew.
    # Hash and decode the same bytes, then use WFDB's physical conversion.
    interleaved = (
        header.fmt == ["16"] * lead_count
        and all(samples == 1 for samples in header.samps_per_frame)
        and not any(header.byte_offset)
        and not any(header.skew)
    )
    try:
        if interleaved:
            contents = signal_path.read_bytes()
            if (
                signal_sha256 is not None
                and sha256(contents).hexdigest() != signal_sha256
            ):
                raise _SignalChecksumMismatch(
                    f"Source checksum mismatch for {signal_path.name}"
                )
            if len(contents) == sample_count * lead_count * 2:
                header.d_signal = np.frombuffer(contents, dtype="<i2").reshape(
                    sample_count, lead_count
                )
                signal: NDArray[np.float64] | None = header.dac()
            else:
                # Keep WFDB's handling of extended or incomplete streams.
                signal = wfdb.rdrecord(str(record_path)).p_signal
        else:
            if signal_sha256 is not None and sha256_file(signal_path) != signal_sha256:
                raise _SignalChecksumMismatch(
                    f"Source checksum mismatch for {signal_path.name}"
                )
            signal = wfdb.rdrecord(str(record_path)).p_signal
    except PtbxlImportError:
        raise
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


def resolve_source_file(root: Path, relative_path: str) -> Path:
    """Resolve a source file within the raw dataset."""
    root = root.resolve()
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root):
        raise PtbxlImportError(f"Source checksum or path mismatch for {relative_path}")
    return path


def verify_source_file(root: Path, source: SourceFile) -> Path:
    """Resolve a raw-relative path and check it against the import manifest."""
    path = resolve_source_file(root, source["path"])
    if sha256_file(path) != source["sha256"]:
        raise PtbxlImportError(f"Source checksum or path mismatch for {source['path']}")
    return path


def _verify_file(root: Path, path: str, checksums: dict[str, str]) -> SourceFile:
    actual = sha256_file(root / path)
    if checksums.get(path) != actual:
        raise PtbxlImportError(f"PTB-XL release checksum mismatch for {path}")
    return {"path": path, "sha256": actual}


def _index_entries(metadata: Path, checksums: dict[str, str]) -> Iterator[EcgEntry]:
    seen: set[int] = set()
    patient_folds: dict[int, int] = {}
    with metadata.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            ecg_id = int(row["ecg_id"])
            # PTB-XL stores integer patient IDs with a decimal suffix.
            patient_id = int(row["patient_id"].removesuffix(".0"))
            fold = int(row["strat_fold"])
            if ecg_id in seen:
                raise PtbxlImportError(f"Duplicate ECG ID {ecg_id}")
            seen.add(ecg_id)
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
                header_path, signal_path = f"{path}.hea", f"{path}.dat"
                for source in (header_path, signal_path):
                    if source not in checksums:
                        raise PtbxlImportError(
                            f"PTB-XL release checksum mismatch for {source}"
                        )
                waveforms[str(rate)] = {
                    "sampling_rate_hz": rate,
                    "shape": (len(LEAD_ORDER), rate * 10),
                    "header": {"path": header_path, "sha256": checksums[header_path]},
                    "signal": {"path": signal_path, "sha256": checksums[signal_path]},
                }
            yield {
                "ecg_id": ecg_id,
                "patient_id": patient_id,
                "strat_fold": fold,
                "scp_codes": ast.literal_eval(row["scp_codes"]),
                "waveforms": waveforms,
            }


def _verify_entry(root: Path, entry: EcgEntry) -> EcgEntry:
    for waveform in entry["waveforms"].values():
        header, signal = waveform["header"], waveform["signal"]
        header_path = root / header["path"]
        if sha256_file(header_path) != header["sha256"]:
            raise PtbxlImportError(
                f"PTB-XL release checksum mismatch for {header['path']}"
            )
        try:
            read_waveform(
                header_path.with_suffix(""),
                waveform["sampling_rate_hz"],
                signal_sha256=signal["sha256"],
            )
        except _SignalChecksumMismatch as error:
            raise PtbxlImportError(
                f"PTB-XL release checksum mismatch for {signal['path']}"
            ) from error
    return entry


def import_ptbxl(
    data_dir: Path,
    manifest_path: Path,
    *,
    checksum_index: Path | None = None,
    workers: int = 1,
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
    total = sum(
        path.startswith("records100/") and path.endswith("_lr.hea")
        for path in checksums
    )
    progress = Progress("ptbxl.import", total)
    entries = []
    for entry in ordered_map(
        partial(_verify_entry, root),
        _index_entries(root / metadata["path"], checksums),
        workers,
    ):
        entries.append(entry)
        progress.update(len(entries))
    entries.sort(key=lambda entry: entry["ecg_id"])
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
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()
    configure_logging()
    try:
        with operation("ptbxl.import"):
            result = import_ptbxl(args.data_dir, args.manifest, workers=args.workers)
    except (OSError, PtbxlImportError) as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True))
