import ast
import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest

from vitrapulse.kaggle import stage_kernel


def test_evaluation_resolves_only_one_canonical_manifest(tmp_path: Path) -> None:
    payload = b'{"run_id":"baseline"}'
    digest = hashlib.sha256(payload).hexdigest()
    staged = tmp_path / "staged"
    with patch(
        "vitrapulse.kaggle.subprocess.check_output", side_effect=["a" * 40, b"archive"]
    ):
        stage_kernel(
            Path.cwd(),
            staged,
            kernel="owner/vp-validation",
            stage="evaluate",
            source="owner/vp-cache",
            cache_sha256="b" * 64,
            run_source="owner/vp-baseline",
            run_sha256=digest,
        )

    entry = ast.parse((staged / "entry.py").read_text())
    matching_file = next(
        node
        for node in entry.body
        if isinstance(node, ast.FunctionDef) and node.name == "matching_file"
    )
    run_lookup = next(
        node
        for node in ast.walk(entry)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "run_doc" for t in node.targets)
    )
    lookup = compile(ast.Module([matching_file, run_lookup], []), "entry.py", "exec")

    mount = tmp_path / "input"
    mlflow = mount / "training/mlruns/1/baseline/artifacts/run.json"
    mlflow.parent.mkdir(parents=True)
    mlflow.write_bytes(payload)
    names: dict[str, object] = {
        "inputs": mount,
        "hashlib": hashlib,
        "CONFIG": {"run_sha256": digest},
    }

    def resolve() -> object:
        exec(lookup, names)  # noqa: S102 - exercise the generated lookup with fake inputs
        return names["run_doc"]

    with pytest.raises(RuntimeError, match="Expected exactly one"):
        resolve()

    run = mount / "training/runs/baseline/run.json"
    run.parent.mkdir(parents=True)
    run.write_bytes(payload)
    assert resolve() == run

    duplicate = mount / "other/runs/baseline/run.json"
    duplicate.parent.mkdir(parents=True)
    duplicate.write_bytes(payload)
    with pytest.raises(RuntimeError, match="Expected exactly one"):
        resolve()
