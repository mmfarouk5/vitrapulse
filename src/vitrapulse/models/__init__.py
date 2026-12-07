"""Resolve the architectures supported by training and inference."""

from vitrapulse.models.baseline_cnn import BaselineCNN, DemographicCNN
from vitrapulse.models.lstm import BaselineLSTM
from vitrapulse.models.per_lead_cnn import PerLeadCNN
from vitrapulse.models.per_lead_cnn_lstm import PerLeadCNNLSTM

DEFAULT_ARCHITECTURE = BaselineCNN.architecture
ARCHITECTURES = {
    BaselineCNN.architecture: BaselineCNN,
    DemographicCNN.architecture: DemographicCNN,
    PerLeadCNN.architecture: PerLeadCNN,
    BaselineLSTM.architecture: BaselineLSTM,
    PerLeadCNNLSTM.architecture: PerLeadCNNLSTM,
}


def build_model(architecture: str, model_config: dict | None = None):
    if not isinstance(architecture, str) or architecture not in ARCHITECTURES:
        raise ValueError(f"Unsupported model architecture {architecture!r}")
    if model_config is not None and not isinstance(model_config, dict):
        raise ValueError("Expected a table of model settings")
    try:
        return ARCHITECTURES[architecture](**(model_config or {}))
    except TypeError as error:
        raise ValueError(f"Invalid settings for {architecture}: {error}") from error


def model_from_settings(settings: dict):
    architecture = settings.get("architecture")
    if not isinstance(architecture, str):
        raise ValueError("Missing or invalid model architecture")
    model_config = settings.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError("Missing model settings")
    return build_model(architecture, model_config)
