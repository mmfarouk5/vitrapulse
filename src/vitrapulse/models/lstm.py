"""Bidirectional or unidirectional LSTM for multi-label 100 Hz ECG classification."""

import torch
from torch import nn

from vitrapulse.models.baseline_cnn import (
    DEFAULT_CLASSIFIER_DROPOUT,
    DEFAULT_HIDDEN_FEATURES,
    build_classifier,
    check_signal_input,
)
from vitrapulse.signals import LEAD_ORDER

DEFAULT_HIDDEN_SIZE = 64
DEFAULT_NUM_LAYERS = 2
DEFAULT_BIDIRECTIONAL = True
DEFAULT_LSTM_DROPOUT = 0.2


def _validate_lstm_hyperparams(
    hidden_size: int,
    num_layers: int,
    bidirectional: bool,
    lstm_dropout: float,
    hidden_features: int,
    classifier_dropout: float,
) -> None:
    """Validate recurrent dimensions, direction flag, classifier width, and dropouts."""
    if type(hidden_size) is not int or hidden_size < 1:
        raise ValueError("Expected a positive integer hidden_size")
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError("Expected a positive integer num_layers")
    if type(bidirectional) is not bool:
        raise ValueError("bidirectional must be a boolean")
    if type(hidden_features) is not int or hidden_features < 1:
        raise ValueError("Expected a positive classifier width")
    if not all(
        type(value) in (float, int) and 0 <= value < 1
        for value in (lstm_dropout, classifier_dropout)
    ):
        raise ValueError("Dropout probabilities must be in [0, 1)")


class BaselineLSTM(nn.Module):
    """Multi-layer LSTM over 12-lead 100 Hz ECG sequences with temporal mean pooling."""

    architecture = "lstm-v1"
    demographic_features = 0

    def __init__(
        self,
        *,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        num_layers: int = DEFAULT_NUM_LAYERS,
        bidirectional: bool = DEFAULT_BIDIRECTIONAL,
        lstm_dropout: float = DEFAULT_LSTM_DROPOUT,
        hidden_features: int = DEFAULT_HIDDEN_FEATURES,
        classifier_dropout: float = DEFAULT_CLASSIFIER_DROPOUT,
    ) -> None:
        super().__init__()
        _validate_lstm_hyperparams(
            hidden_size,
            num_layers,
            bidirectional,
            lstm_dropout,
            hidden_features,
            classifier_dropout,
        )

        self.model_config = {
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "bidirectional": bidirectional,
            "lstm_dropout": float(lstm_dropout),
            "hidden_features": hidden_features,
            "classifier_dropout": float(classifier_dropout),
        }

        self.lstm = nn.LSTM(
            input_size=len(LEAD_ORDER),
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=float(lstm_dropout) if num_layers > 1 else 0.0,
        )
        self.lstm_drop = nn.Dropout(lstm_dropout)
        out_features = hidden_size * (2 if bidirectional else 1)
        self.project, self.head = build_classifier(
            out_features, hidden_features, classifier_dropout
        )

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        check_signal_input(signal)
        sequence = signal.transpose(1, 2)
        output, _ = self.lstm(sequence)
        pooled = self.lstm_drop(output.mean(dim=1))
        return self.head(self.project(pooled))
