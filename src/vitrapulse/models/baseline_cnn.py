"""Four-layer 1D CNN for multi-label classification of native 100 Hz ECGs."""

import torch
from torch import nn

from vitrapulse.demographics import FEATURE_ORDER
from vitrapulse.labels import LABEL_ORDER
from vitrapulse.signals import LEAD_ORDER

DEFAULT_CHANNELS = (32, 64, 128, 128)
DEFAULT_KERNEL_SIZE = 7
DEFAULT_HIDDEN_FEATURES = 64
DEFAULT_BATCH_NORM = True
DEFAULT_FEATURE_DROPOUT = 0.1
DEFAULT_CLASSIFIER_DROPOUT = 0.3


def baseline_defaults() -> dict:
    return {
        "channels": list(DEFAULT_CHANNELS),
        "kernel_size": DEFAULT_KERNEL_SIZE,
        "hidden_features": DEFAULT_HIDDEN_FEATURES,
        "batch_norm": DEFAULT_BATCH_NORM,
        "feature_dropout": DEFAULT_FEATURE_DROPOUT,
        "classifier_dropout": DEFAULT_CLASSIFIER_DROPOUT,
    }


def _check_input(signal: torch.Tensor) -> None:
    if signal.ndim != 3 or tuple(signal.shape[1:]) != (len(LEAD_ORDER), 1000):
        raise ValueError("Expected [batch, 12, 1000] native mV input")


class BaselineCNN(nn.Module):
    architecture = "baseline-cnn-v1"
    demographic_features = 0

    def __init__(
        self,
        *,
        channels: tuple[int, ...] | list[int] = DEFAULT_CHANNELS,
        kernel_size: int = DEFAULT_KERNEL_SIZE,
        hidden_features: int = DEFAULT_HIDDEN_FEATURES,
        batch_norm: bool = DEFAULT_BATCH_NORM,
        feature_dropout: float = DEFAULT_FEATURE_DROPOUT,
        classifier_dropout: float = DEFAULT_CLASSIFIER_DROPOUT,
    ) -> None:
        super().__init__()
        if (
            not isinstance(channels, (tuple, list))
            or len(channels) != 4
            or not all(type(width) is int and width > 0 for width in channels)
        ):
            raise ValueError("Expected four positive convolution widths")
        if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("Expected a positive odd kernel size")
        if type(hidden_features) is not int or hidden_features < 1:
            raise ValueError("Expected a positive classifier width")
        if type(batch_norm) is not bool:
            raise ValueError("batch_norm must be a boolean")
        if not all(
            type(value) in (float, int) and 0 <= value < 1
            for value in (feature_dropout, classifier_dropout)
        ):
            raise ValueError("Dropout probabilities must be in [0, 1)")

        self.model_config = {
            "channels": list(channels),
            "kernel_size": kernel_size,
            "hidden_features": hidden_features,
            "batch_norm": batch_norm,
            "feature_dropout": float(feature_dropout),
            "classifier_dropout": float(classifier_dropout),
        }
        blocks = []
        inputs = len(LEAD_ORDER)
        for width in channels:
            blocks.extend(
                [
                    nn.Conv1d(
                        inputs,
                        width,
                        kernel_size,
                        padding=kernel_size // 2,
                        bias=not batch_norm,
                    ),
                    nn.BatchNorm1d(width) if batch_norm else nn.Identity(),
                    nn.ReLU(),
                    nn.MaxPool1d(2),
                    nn.Dropout1d(feature_dropout),
                ]
            )
            inputs = width
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool1d(1))
        self.project = nn.Sequential(
            nn.Linear(inputs + self.demographic_features, hidden_features),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
        )
        self.head = nn.Linear(hidden_features, len(LABEL_ORDER))

    def _pooled_features(self, signal: torch.Tensor) -> torch.Tensor:
        _check_input(signal)
        return self.features(signal).squeeze(-1)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        features = self._pooled_features(signal)
        return self.head(self.project(features))


class DemographicCNN(BaselineCNN):
    architecture = "baseline-cnn-age-sex-v1"
    demographic_features = len(FEATURE_ORDER)

    def forward(self, signal: torch.Tensor, demographics: torch.Tensor) -> torch.Tensor:
        features = self._pooled_features(signal)
        if demographics.shape != (signal.shape[0], self.demographic_features):
            raise ValueError("Expected [batch, 2] age and sex features")
        return self.head(self.project(torch.cat((features, demographics), dim=1)))
