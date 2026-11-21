"""Verify a frozen ECG package and run its ONNX model with shared preprocessing."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from vitrapulse.data.preprocessing import PREPROCESSING_VERSION, VARIANTS, Variant
from vitrapulse.data.ptbxl import LEAD_ORDER, sha256_file
from vitrapulse.data.signals import (
    FILTERS,
    Normalization,
    Signal,
    filter_trace,
    validate_trace,
)
from vitrapulse.labels.mapping import LABEL_ORDER

RATE = 100
SHAPE = (len(LEAD_ORDER), RATE * 10)


@dataclass(frozen=True)
class Package:
    directory: Path
    digest: str
    version: str
    checkpoint_sha256: str
    frozen_sha256: str
    run_id: str
    variant: Variant
    normalization: Normalization
    thresholds: tuple[float, ...]
    batch_sizes: tuple[int, ...]

    def transform(self, trace: Signal) -> NDArray[np.float32]:
        validate_trace(trace, RATE)
        prepared = trace if self.variant == "raw" else filter_trace(trace, RATE)
        return self.normalization.apply(prepared).astype(np.float32)


def load_package(directory: Path, expected_sha256: str) -> Package:
    manifest = directory / "manifest.json"
    verified_hash = sha256_file(manifest)
    if verified_hash != expected_sha256:
        raise ValueError("Package manifest checksum mismatch")
    doc = json.loads(manifest.read_bytes())
    thresholds = tuple(doc["thresholds"])
    batches = tuple(doc["supported_batch_sizes"])
    variant = cast(Variant, doc["preprocessing"]["variant"])
    fit = Normalization(**doc["preprocessing"]["normalization"])
    if (
        doc["schema_version"] != 1
        or not str(doc["version"]).strip()
        or tuple(doc["class_order"]) != LABEL_ORDER
        or tuple(doc["lead_order"]) != LEAD_ORDER
        or tuple(doc["shape"]) != SHAPE
        or doc["rate"] != RATE
        or doc["units"] != "mV"
        or doc["preprocessing"]["version"] != PREPROCESSING_VERSION
        or doc["preprocessing"]["filter"] != asdict(FILTERS[RATE])
        or variant not in VARIANTS
        or set(doc["files"]) != {"checkpoint.pt", "model.onnx"}
        or len(thresholds) != len(LABEL_ORDER)
        or not all(0 <= v <= 1 for v in thresholds)
        or not batches
        or 1 not in batches
        or tuple(sorted(set(batches))) != batches
        or any(type(v) is not int or v < 1 for v in batches)
        or any(
            len(seq) != SHAPE[0] or not np.isfinite(seq).all()
            for seq in (fit.mean_mv, fit.std_mv, fit.scale_mv)
        )
        or any(v <= 0 for v in fit.scale_mv)
    ):
        raise ValueError("Incompatible serving package")
    for name, digest in doc["files"].items():
        if sha256_file(directory / name) != digest:
            raise ValueError(f"Package file checksum mismatch for {name}")
    return Package(
        directory,
        verified_hash,
        doc["version"],
        doc["files"]["checkpoint.pt"],
        doc["frozen_sha256"],
        doc["run_id"],
        variant,
        fit,
        thresholds,
        batches,
    )


def flags_at_thresholds(
    scores: NDArray[np.float64], thresholds: tuple[float, ...]
) -> NDArray[np.bool_]:
    if (
        scores.ndim != 2
        or scores.shape[1] != len(LABEL_ORDER)
        or len(thresholds) != len(LABEL_ORDER)
        or not np.isfinite(scores).all()
        or not ((0 <= scores) & (scores <= 1)).all()
        or not all(0 <= threshold <= 1 for threshold in thresholds)
    ):
        raise ValueError("Invalid ordered probabilities or thresholds")
    return scores >= np.asarray(thresholds)


def score_logits(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    # logaddexp avoids overflow for finite logits far from zero.
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite model output")
    return np.exp(-np.logaddexp(0.0, -logits))


class OnnxScorer:
    def __init__(self, package: Package) -> None:
        import onnxruntime  # type: ignore[import-untyped]

        self.package = package
        self.session = onnxruntime.InferenceSession(
            str(package.directory / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        [input_info] = self.session.get_inputs()
        [output_info] = self.session.get_outputs()
        if (
            input_info.name != "ecg"
            or input_info.type != "tensor(float)"
            or tuple(input_info.shape[1:]) != SHAPE
            or output_info.name != "logits"
            or output_info.type != "tensor(float)"
            or output_info.shape[1:] != [len(LABEL_ORDER)]
        ):
            raise ValueError("ONNX input or output contract mismatch")

    def scores(self, traces: list[Signal]) -> NDArray[np.float64]:
        if len(traces) not in self.package.batch_sizes:
            raise ValueError("Unsupported batch size")
        batch = np.stack([self.package.transform(trace) for trace in traces])
        [logits] = self.session.run(["logits"], {"ecg": batch})
        result = np.asarray(logits, dtype=np.float64)
        if result.shape != (len(traces), len(LABEL_ORDER)):
            raise ValueError("Invalid ONNX logits shape")
        return score_logits(result)
