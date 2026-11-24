"""Persist a frozen model, validated preprocessing contract and seven thresholds."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from vitrapulse.labels import LABEL_ORDER, MAPPING_VERSION
from vitrapulse.model import SIGNAL_SETTINGS, BaselineCNN
from vitrapulse.preprocess import PREPROCESSING_VERSION


def metadata(thresholds, dataset_version: str, code_revision: str) -> dict:
    return {
        "format_version": 1,
        "architecture": "baseline-cnn-v1",
        "label_order": list(LABEL_ORDER),
        "mapping_version": MAPPING_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "preprocessing": SIGNAL_SETTINGS.copy(),
        "thresholds": [float(t) for t in thresholds],
        "dataset_version": dataset_version,
        "code_revision": code_revision,
    }


def _validate(meta: dict) -> None:
    if meta.get("label_order") != list(LABEL_ORDER):
        raise ValueError("Incompatible bundle label order")
    if (
        meta.get("preprocessing_version") != PREPROCESSING_VERSION
        or meta.get("preprocessing") != SIGNAL_SETTINGS
        or meta.get("mapping_version") != MAPPING_VERSION
    ):
        raise ValueError("Incompatible bundle preprocessing settings or version")
    if meta.get("format_version") != 1 or meta.get("architecture") != "baseline-cnn-v1":
        raise ValueError("Unsupported model bundle format or architecture")
    thresholds = meta.get("thresholds")
    if (
        not isinstance(thresholds, list)
        or len(thresholds) != len(LABEL_ORDER)
        or not all(type(t) in (float, int) and 0 <= t <= 1 for t in thresholds)
    ):
        raise ValueError("Expected seven finite probability thresholds")
    if not meta.get("dataset_version") or not meta.get("code_revision"):
        raise ValueError("Missing dataset version or code revision")


def save_bundle(path: Path, model: BaselineCNN, meta: dict) -> Path:
    _validate(meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staged = Path(temp.name)
    try:
        torch.save({"metadata": meta, "weights": model.state_dict()}, staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return path


def load_bundle(path: Path) -> tuple[BaselineCNN, dict]:
    document = torch.load(path, map_location="cpu", weights_only=True)
    meta = document["metadata"]
    _validate(meta)
    model = BaselineCNN()
    model.load_state_dict(document["weights"], strict=True)
    return model.eval(), meta


def fixture_bundle(path: Path) -> Path:
    """Deterministic test weights for the local review workflow."""
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(17)
        model = BaselineCNN()
        model.head.bias.copy_(torch.tensor([2.0, 1.8, -2.0, -2.0, -2.0, -2.0, -2.0]))
    return save_bundle(path, model, metadata([0.5] * 7, "synthetic-t17", "fixture-v1"))
