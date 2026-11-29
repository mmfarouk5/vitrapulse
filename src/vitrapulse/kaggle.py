"""Prepare a private Kaggle script locally, with no API calls or credentials."""

import argparse
import base64
import io
import json
import re
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from vitrapulse.experiment import load_experiment
from vitrapulse.kaggle_runner import commands

DATASET = "prinintya/ptbxl-103"
MODULES = (
    "__init__",
    "bundle",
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
) -> dict:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*/[a-z0-9]+(?:-[a-z0-9]+)*", job_id):
        raise ValueError("Expected a Kaggle job ID in owner/kernel-slug form")
    if epochs is not None and epochs < 1:
        raise ValueError("Epochs must be positive")
    load_experiment(config)
    slug = job_id.split("/")[1]
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    payload = io.BytesIO()
    with ZipFile(payload, "w", compression=ZIP_DEFLATED) as archive:
        for filename in [
            "pyproject.toml",
            "uv.lock",
            "README.md",
            ".python-version",
            *(f"src/vitrapulse/{name}.py" for name in MODULES),
            *(
                path.relative_to(root).as_posix()
                for path in sorted((root / "src/vitrapulse/models").glob("*.py"))
            ),
        ]:
            archive.write(root / filename, arcname=filename)
        if config is not None:
            archive.write(config, arcname="experiment.toml")
    destination.mkdir(parents=True, exist_ok=True)
    script = "run.py"
    (destination / script).write_text(
        _LAUNCHER.format(
            revision=revision,
            epochs=epochs,
            config=Path("<staged-config>") if config is not None else None,
            source=base64.b85encode(payload.getvalue()).decode("ascii"),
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
        "dataset_sources": [DATASET],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (destination / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return {
        "files": [script, "kernel-metadata.json"],
        "kernel": metadata,
        "code_revision": revision,
        "commands": commands(
            "<mounted-release>",
            "<temporary-processed>",
            Path("/kaggle/working"),
            fixture=False,
            revision=revision,
            epochs=epochs,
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
                ),
                indent=2,
            )
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
