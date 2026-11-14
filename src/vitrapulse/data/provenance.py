"""Dataset provenance and upstream checksum verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

from vitrapulse.data.constants import (
    DATASET_DOI,
    DATASET_LICENSE,
    DATASET_NAME,
    DATASET_URL,
    DATASET_VERSION,
    KAGGLE_MIRROR_URL,
    MAPPING_VERSION,
)
from vitrapulse.data.errors import DatasetValidationError

REQUIRED_UPSTREAM_FILES = (
    "LICENSE.txt",
    "ptbxl_database.csv",
    "ptbxl_v103_changelog.txt",
    "scp_statements.csv",
)


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checksum_manifest(path: Path) -> dict[str, str]:
    """Read the official PTB-XL SHA256SUMS manifest."""
    checksums: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2 or len(parts[0]) != 64:
                raise DatasetValidationError(
                    f"Invalid checksum manifest line {line_number}"
                )
            checksums[parts[1].removeprefix("./")] = parts[0].lower()
    return checksums


def verify_upstream_files(data_dir: Path) -> dict[str, str]:
    """Verify the pinned metadata files against the official manifest."""
    manifest_path = data_dir / "SHA256SUMS.txt"
    if not manifest_path.is_file():
        raise DatasetValidationError(f"Missing checksum manifest: {manifest_path}")
    manifest = load_checksum_manifest(manifest_path)
    verified: dict[str, str] = {}
    for filename in REQUIRED_UPSTREAM_FILES:
        path = data_dir / filename
        if not path.is_file():
            raise DatasetValidationError(f"Missing PTB-XL file: {path}")
        expected = manifest.get(filename)
        if expected is None:
            raise DatasetValidationError(
                f"Official manifest has no checksum for {filename}"
            )
        observed = sha256_file(path)
        if observed != expected:
            raise DatasetValidationError(
                f"Checksum mismatch for {filename}: expected {expected}, got {observed}"
            )
        verified[filename] = observed
    return verified


def provenance_record(
    *,
    verified_files: dict[str, str],
    mapping_sha256: str,
) -> dict[str, object]:
    """Build a serializable, version-pinned provenance record."""
    return {
        "dataset": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "doi": DATASET_DOI,
        "canonical_source": DATASET_URL,
        "download_mirror": KAGGLE_MIRROR_URL,
        "license": DATASET_LICENSE,
        "mapping_version": MAPPING_VERSION,
        "mapping_sha256": mapping_sha256,
        "verified_upstream_files": dict(sorted(verified_files.items())),
    }
