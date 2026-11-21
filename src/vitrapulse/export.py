"""Package a verified PyTorch checkpoint, ONNX graph, and release thresholds."""

import json
import platform
import shutil
import time
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from vitrapulse.data.artifacts import json_bytes
from vitrapulse.data.cache import load_cache
from vitrapulse.data.preprocessing import PREPROCESSING_VERSION
from vitrapulse.data.ptbxl import LEAD_ORDER, sha256_file
from vitrapulse.data.signals import FILTERS
from vitrapulse.labels.mapping import LABEL_ORDER
from vitrapulse.serving import (
    RATE,
    SHAPE,
    OnnxScorer,
    flags_at_thresholds,
    load_package,
    score_logits,
)
from vitrapulse.training import load_checkpoint


def export_package(
    cache_dir: Path,
    run_dir: Path,
    frozen_file: Path,
    policy_file: Path,
    workload_file: Path,
    destination: Path,
    *,
    version: str,
) -> str:
    cache = load_cache(cache_dir)
    policy = json.loads(policy_file.read_bytes())
    run = json.loads((run_dir / "run.json").read_bytes())
    frozen = json.loads(frozen_file.read_bytes())
    checkpoint = run_dir / "checkpoint.pt"
    batches = tuple(policy["batch_sizes"])
    workload = np.load(workload_file, allow_pickle=False)
    atol = float(policy["score_atol"])
    if (
        cache.rate != RATE
        or not version.strip()
        or not str(policy["approval"]).strip()
        or not np.isfinite(atol)
        or atol <= 0
        or 1 not in batches
        or tuple(sorted(set(batches))) != batches
        or any(type(v) is not int or v < 1 for v in batches)
        or workload.ndim != 3
        or workload.shape[1:] != SHAPE
        or len(workload) < max(batches)
        or run["checkpoint_sha256"] != sha256_file(checkpoint)
        or run["cache_sha256"] != cache.manifest_sha256
        or tuple(frozen["class_order"]) != LABEL_ORDER
        or any(
            frozen[key] != run[key]
            for key in ("checkpoint_sha256", "cache_sha256", "run_id")
        )
    ):
        raise ValueError(
            "Release policy, workload, model, or frozen selection mismatch"
        )
    model = load_checkpoint(checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "package"
        stage.mkdir()
        shutil.copyfile(checkpoint, stage / "checkpoint.pt")
        torch.onnx.export(
            model,
            (torch.zeros((1, *SHAPE)),),
            stage / "model.onnx",
            dynamo=False,
            input_names=["ecg"],
            output_names=["logits"],
            dynamic_axes={"ecg": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
        )
        contract = {
            "schema_version": 1,
            "version": version,
            "class_order": LABEL_ORDER,
            "lead_order": LEAD_ORDER,
            "rate": RATE,
            "shape": SHAPE,
            "units": "mV",
            "thresholds": frozen["thresholds"],
            "supported_batch_sizes": batches,
            "run_id": run["run_id"],
            "commit": run["commit"],
            "cache_sha256": cache.manifest_sha256,
            "frozen_sha256": sha256_file(frozen_file),
            "preprocessing": {
                "version": PREPROCESSING_VERSION,
                "variant": cache.variant,
                "filter": asdict(FILTERS[RATE]),
                "normalization": asdict(cache.normalization),
                "sha256": cache.preprocessing_sha256,
            },
            "policy_sha256": sha256_file(policy_file),
            "workload_sha256": sha256_file(workload_file),
            "files": {
                name: sha256_file(stage / name)
                for name in ("checkpoint.pt", "model.onnx")
            },
        }
        manifest = stage / "manifest.json"
        manifest.write_bytes(json_bytes(contract))
        digest = sha256_file(manifest)
        package = load_package(stage, digest)
        scorer = OnnxScorer(package)
        checks = []
        for size in batches:
            traces = list(workload[:size].astype(np.float64))
            model_batch = torch.from_numpy(
                np.stack([package.transform(trace) for trace in traces])
            )
            with torch.inference_mode():
                pt_scores = score_logits(model(model_batch).numpy().astype(np.float64))
            started = time.perf_counter()
            ort_scores = scorer.scores(traces)
            elapsed = time.perf_counter() - started
            error = float(np.max(np.abs(pt_scores - ort_scores)))
            if error > atol or not np.array_equal(
                flags_at_thresholds(pt_scores, package.thresholds),
                flags_at_thresholds(ort_scores, package.thresholds),
            ):
                raise ValueError(f"Package parity failed for batch size {size}")
            checks.append(
                {"size": size, "max_abs_error": error, "duration_seconds": elapsed}
            )
        (stage / "parity.json").write_bytes(
            json_bytes(
                {
                    "package_sha256": digest,
                    "workload_sha256": contract["workload_sha256"],
                    "machine": platform.platform(),
                    "onnx_bytes": (stage / "model.onnx").stat().st_size,
                    "batches": checks,
                }
            )
        )
        if destination.exists():
            raise FileExistsError("Use a fresh package directory for each release")
        stage.rename(destination)
    return digest


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    for name in ("cache", "run", "frozen", "policy", "workload", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "package_sha256": export_package(
                    args.cache,
                    args.run,
                    args.frozen,
                    args.policy,
                    args.workload,
                    args.output,
                    version=args.version,
                )
            }
        )
    )
