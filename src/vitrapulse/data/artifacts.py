"""Publish small, immutable dataset artifacts together."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from vitrapulse.data.ptbxl import sha256_file


def json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def publish_artifact(directory: Path, files: dict[str, bytes]) -> None:
    """Publish a complete directory, or reuse a byte-identical existing version."""
    directory = directory.resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staging = Path(temporary) / "artifact"
        staging.mkdir()
        for name, contents in files.items():
            (staging / name).write_bytes(contents)
        try:
            staging.rename(directory)
        except OSError:
            if not directory.is_dir():
                raise
            for name, contents in files.items():
                path = directory / name
                if (
                    not path.is_file()
                    or sha256_file(path) != sha256(contents).hexdigest()
                ):
                    raise ValueError(
                        f"Artifact differs at {path}; use a new version directory"
                    ) from None
