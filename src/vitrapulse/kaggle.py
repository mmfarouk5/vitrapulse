"""Prepare a private Kaggle script locally, with no API calls or credentials."""

import argparse
import base64
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from vitrapulse.demographics import FILENAME
from vitrapulse.experiment import load_experiment
from vitrapulse.kaggle_runner import commands
from vitrapulse.models.baseline_cnn import DemographicCNN
from vitrapulse.preprocess import DEFAULT_OUTPUT

DATASET = "prinintya/ptbxl-103"
PREPARED_SOURCE = "mmfarouk/vitrapulse-ptbxl-100hz-v2"
JOB_REFERENCE = re.compile(r"[a-z0-9][a-z0-9-]*/[a-z0-9]+(?:-[a-z0-9]+)*")
MODULES = (
    "__init__",
    "bundle",
    "demographics",
    "evaluation",
    "experiment",
    "kaggle_runner",
    "label_audit",
    "labels",
    "logging",
    "model",
    "preprocess",
    "ptbxl",
    "signals",
    "tracking",
    "train",
    "waveforms",
)

# Kaggle uploads the code_file, so it must contain the package and lock itself.
_LAUNCHER = """from base64 import b85decode
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

REVISION = {revision!r}
EPOCHS = {epochs!r}
PREPROCESS_ONLY = {preprocess_only!r}
SOURCE = {source!r}

if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        project = Path(temp)
        with ZipFile(BytesIO(b85decode(SOURCE))) as archive:
            archive.extractall(project)
        executable = sys.executable
        env = os.environ.copy()
        env["PYTHONPATH"] = str(project / "src")
        if "--fixture" not in sys.argv[1:]:
            uv = shutil.which("uv")
            if not uv:
                subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(project / "bootstrap"), "uv==0.10.9"], check=True)
                uv = str(project / "bootstrap/bin/uv")
            # The project interpreter avoids Kaggle host sitecustomize imports.
            env["UV_PYTHON_INSTALL_DIR"] = str(project / "python")
            env["UV_PROJECT_ENVIRONMENT"] = str(project / ".venv")
            subprocess.run([uv, "python", "install", "--no-bin", "3.13"], env=env, check=True)
            python = subprocess.check_output([uv, "python", "find", "--managed-python", "--no-project", "3.13"], env=env, cwd=project, text=True).strip()
            subprocess.run([uv, "sync", "--locked", "--no-dev", "--group", "training", "--python", python], cwd=project, env=env, check=True)
            executable = str(project / ".venv/bin/python")
        options = []
        if PREPROCESS_ONLY:
            options.append("--preprocess-only")
        if EPOCHS is not None:
            options.extend(["--epochs", str(EPOCHS)])
        config = project / "experiment.toml"
        if config.exists():
            options.extend(["--config", str(config)])
        subprocess.run([executable, "-m", "vitrapulse.kaggle_runner", "--code-revision", REVISION, *options, *sys.argv[1:]], env=env, check=True)
"""


def prepare(
    root: Path,
    destination: Path,
    job_id: str,
    epochs: int | None = None,
    *,
    config: Path | None = None,
    preprocess_only: bool = False,
    prepared_source: str = PREPARED_SOURCE,
) -> dict:
    if not JOB_REFERENCE.fullmatch(job_id):
        raise ValueError("Expected a Kaggle job ID in owner/kernel-slug form")
    if not preprocess_only:
        if not JOB_REFERENCE.fullmatch(prepared_source):
            raise ValueError("Expected a prepared source in owner/kernel-slug form")
        if job_id == prepared_source:
            raise ValueError("The training job ID must differ from its prepared source")
    if epochs is not None and epochs < 1:
        raise ValueError("Epochs must be positive")
    if preprocess_only and (epochs is not None or config is not None):
        raise ValueError(
            "Preprocessing only does not accept epochs or a training config"
        )
    uses_demographics = (
        load_experiment(config).architecture == DemographicCNN.architecture
    )
    slug = job_id.split("/")[1]
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    files = [
        "pyproject.toml",
        "uv.lock",
        "README.md",
        ".python-version",
        *(f"src/vitrapulse/{name}.py" for name in MODULES),
        *(
            path.relative_to(root).as_posix()
            for path in sorted((root / "src/vitrapulse/models").glob("*.py"))
        ),
    ]
    payload = io.BytesIO()
    with ZipFile(payload, "w", compression=ZIP_DEFLATED) as archive:
        for filename in files:
            archive.write(root / filename, arcname=filename)
        if config is not None:
            archive.write(config, arcname="experiment.toml")
    source = payload.getvalue()
    if subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            *files,
        ]
    ):
        revision += f"+worktree.{hashlib.sha256(source).hexdigest()[:12]}"
    destination.mkdir(parents=True, exist_ok=True)
    script = "run.py"
    (destination / script).write_text(
        _LAUNCHER.format(
            revision=revision,
            epochs=epochs,
            preprocess_only=preprocess_only,
            source=base64.b85encode(source).decode("ascii"),
        )
    )
    metadata = {
        "id": job_id,
        "title": slug.replace("-", " ").title(),
        "code_file": script,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": True,
        "dataset_sources": [DATASET] if preprocess_only or uses_demographics else [],
        "competition_sources": [],
        "kernel_sources": [] if preprocess_only else [prepared_source],
    }
    (destination / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    output = Path("/kaggle/working")
    return {
        "files": [script, "kernel-metadata.json"],
        "kernel": metadata,
        "code_revision": revision,
        "commands": commands(
            "<mounted-release>" if preprocess_only else None,
            output / DEFAULT_OUTPUT.name
            if preprocess_only
            else "<mounted-prepared-dataset>",
            output,
            fixture=False,
            revision=revision,
            epochs=epochs,
            config=Path("<staged-config>") if config is not None else None,
            preprocess_only=preprocess_only,
            metadata_csv=Path("<mounted-ptbxl_database.csv>")
            if uses_demographics
            else None,
            demographics=Path("<temporary-directory>") / FILENAME
            if uses_demographics
            else None,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", required=True, help="owner/kernel-slug")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/kaggle-baseline/job"),
        help="directory for the staged Kaggle job (default: %(default)s)",
    )
    parser.add_argument("--epochs", type=int, help="Override configured epochs")
    parser.add_argument("--config", type=Path, help="TOML experiment settings to embed")
    parser.add_argument(
        "--preprocess-only",
        action="store_true",
        help="Save the prepared dataset as Kaggle job output",
    )
    parser.add_argument(
        "--prepared-source",
        default=PREPARED_SOURCE,
        help="Kaggle job supplying prepared training data (default: %(default)s)",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path.cwd(),
        help="checkout containing src and uv.lock",
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                prepare(
                    args.project,
                    args.output,
                    args.job_id,
                    args.epochs,
                    config=args.config,
                    preprocess_only=args.preprocess_only,
                    prepared_source=args.prepared_source,
                ),
                indent=2,
            )
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
