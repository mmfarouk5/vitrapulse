"""Per-lead 1D CNN frontend with mid cross-lead fusion and Bidirectional LSTM."""

import torch
from torch import nn

from vitrapulse.models.baseline_cnn import (
    DEFAULT_BATCH_NORM,
    DEFAULT_CLASSIFIER_DROPOUT,
    DEFAULT_FEATURE_DROPOUT,
    DEFAULT_HIDDEN_FEATURES,
    build_classifier,
    check_signal_input,
    validate_common_hyperparams,
)
from vitrapulse.models.lstm import (
    DEFAULT_BIDIRECTIONAL,
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_LSTM_DROPOUT,
    DEFAULT_NUM_LAYERS,
    validate_lstm_hyperparams,
)
from vitrapulse.models.per_lead_cnn import DEFAULT_KERNEL_SIZE, build_per_lead_stages

DEFAULT_MID_BRANCH_CHANNELS = (8, 16)
DEFAULT_MID_JOINT_CHANNELS = (96, 96)


class PerLeadCNNLSTM(nn.Module):
    """Per-lead CNN branches + joint fusion followed by an LSTM sequence encoder."""

    architecture = "per-lead-cnn-lstm-v1"
    demographic_features = 0

    def __init__(
        self,
        *,
        branch_channels: tuple[int, ...] | list[int] = DEFAULT_MID_BRANCH_CHANNELS,
        joint_channels: tuple[int, ...] | list[int] = DEFAULT_MID_JOINT_CHANNELS,
        kernel_size: int = DEFAULT_KERNEL_SIZE,
        lstm_hidden: int = DEFAULT_HIDDEN_SIZE,
        lstm_layers: int = DEFAULT_NUM_LAYERS,
        bidirectional: bool = DEFAULT_BIDIRECTIONAL,
        lstm_dropout: float = DEFAULT_LSTM_DROPOUT,
        hidden_features: int = DEFAULT_HIDDEN_FEATURES,
        batch_norm: bool = DEFAULT_BATCH_NORM,
        feature_dropout: float = DEFAULT_FEATURE_DROPOUT,
        classifier_dropout: float = DEFAULT_CLASSIFIER_DROPOUT,
    ) -> None:
        super().__init__()
        validate_common_hyperparams(
            kernel_size,
            hidden_features,
            batch_norm,
            feature_dropout,
            classifier_dropout,
        )
        validate_lstm_hyperparams(
            lstm_hidden,
            lstm_layers,
            bidirectional,
            lstm_dropout,
            hidden_features,
            classifier_dropout,
        )
        self.branches, self.joint, cnn_features = build_per_lead_stages(
            branch_channels,
            joint_channels,
            kernel_size=kernel_size,
            batch_norm=batch_norm,
            feature_dropout=feature_dropout,
        )

        self.model_config = {
            "branch_channels": list(branch_channels),
            "joint_channels": list(joint_channels),
            "kernel_size": kernel_size,
            "lstm_hidden": lstm_hidden,
            "lstm_layers": lstm_layers,
            "bidirectional": bidirectional,
            "lstm_dropout": float(lstm_dropout),
            "hidden_features": hidden_features,
            "batch_norm": batch_norm,
            "feature_dropout": float(feature_dropout),
            "classifier_dropout": float(classifier_dropout),
        }

        self.lstm = nn.LSTM(
            input_size=cnn_features,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=float(lstm_dropout) if lstm_layers > 1 else 0.0,
        )
        self.lstm_drop = nn.Dropout(lstm_dropout)
        out_features = lstm_hidden * (2 if bidirectional else 1)
        self.project, self.head = build_classifier(
            out_features, hidden_features, classifier_dropout
        )

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        check_signal_input(signal)
        features = self.joint(self.branches(signal))
        output, _ = self.lstm(features.transpose(1, 2))
        pooled = self.lstm_drop(output.mean(dim=1))
        return self.head(self.project(pooled))
