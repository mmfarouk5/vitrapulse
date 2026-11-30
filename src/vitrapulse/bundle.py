"""Persist a frozen model, validated preprocessing contract and seven thresholds."""

from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from vitrapulse.demographics import validate_transform
from vitrapulse.labels import LABEL_ORDER, MAPPING_VERSION
from vitrapulse.model import SIGNAL_SETTINGS
from vitrapulse.models import DEFAULT_ARCHITECTURE, model_from_settings
from vitrapulse.models.baseline_cnn import (
    BaselineCNN,
    DemographicCNN,
    baseline_defaults,
)
from vitrapulse.preprocess import PREPROCESSING_VERSION


def metadata(
    thresholds,
    dataset_version: str,
    code_revision: str,
    *,
    model=None,
    demographics: dict | None = None,
) -> dict:
    settings = {
        "format_version": 1,
        "architecture": model.architecture
        if model is not None
        else DEFAULT_ARCHITECTURE,
        "model_config": deepcopy(model.model_config)
        if model is not None
        else baseline_defaults(),
        "label_order": list(LABEL_ORDER),
        "mapping_version": MAPPING_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "preprocessing": SIGNAL_SETTINGS.copy(),
        "thresholds": [float(t) for t in thresholds],
        "dataset_version": dataset_version,
        "code_revision": code_revision,
    }
    if demographics is not None:
        settings["demographics"] = deepcopy(demographics)
    return settings


def _validate(meta: dict) -> None:
    if meta.get("label_order") != list(LABEL_ORDER):
        raise ValueError("Incompatible bundle label order")
    if (
        meta.get("preprocessing_version") != PREPROCESSING_VERSION
        or meta.get("preprocessing") != SIGNAL_SETTINGS
        or meta.get("mapping_version") != MAPPING_VERSION
    ):
        raise ValueError("Incompatible bundle preprocessing settings or version")
    if meta.get("format_version") != 1 or "architecture" not in meta:
        raise ValueError("Unsupported model bundle format or architecture")
    if meta["architecture"] == DemographicCNN.architecture:
        validate_transform(meta.get("demographics"))
    elif "demographics" in meta:
        raise ValueError("Unexpected demographic settings for this bundle")
    thresholds = meta.get("thresholds")
    if (
        not isinstance(thresholds, list)
        or len(thresholds) != len(LABEL_ORDER)
        or not all(type(t) in (float, int) and 0 <= t <= 1 for t in thresholds)
    ):
        raise ValueError("Expected seven finite probability thresholds")
    if not meta.get("dataset_version") or not meta.get("code_revision"):
        raise ValueError("Missing dataset version or code revision")


def save_model_state(path: Path, document: dict) -> Path:
    """Publish a checkpoint or bundle only after the complete state is written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staged = Path(temp.name)
    try:
        torch.save(document, staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return path


def save_bundle(path: Path, model: torch.nn.Module, meta: dict) -> Path:
    _validate(meta)
    if (
        meta["architecture"] != model.architecture
        or meta.get("model_config") != model.model_config
    ):
        raise ValueError("Bundle architecture or settings differ from the model")
    return save_model_state(path, {"metadata": meta, "weights": model.state_dict()})


def load_bundle(path: Path) -> tuple[torch.nn.Module, dict]:
    document = torch.load(path, map_location="cpu", weights_only=True)
    meta = document["metadata"]
    _validate(meta)
    model = model_from_settings(meta)
    model.load_state_dict(document["weights"], strict=True)
    return model.eval(), meta


def fixture_bundle(path: Path) -> Path:
    """Deterministic test weights for the local review workflow."""
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(17)
        model = BaselineCNN()
        model.head.bias.copy_(torch.tensor([2.0, 1.8, -2.0, -2.0, -2.0, -2.0, -2.0]))
    return save_bundle(path, model, metadata([0.5] * 7, "synthetic", "fixture-v1"))
