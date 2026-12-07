"""Per-lead 1D CNN using grouped convolutions with optional pre-pooling joint fusion."""

import torch
from torch import nn

from vitrapulse.models.baseline_cnn import (
    DEFAULT_BATCH_NORM,
    DEFAULT_CLASSIFIER_DROPOUT,
    DEFAULT_FEATURE_DROPOUT,
    DEFAULT_HIDDEN_FEATURES,
    build_classifier,
    check_signal_input,
    conv_block,
    validate_channel_widths,
    validate_common_hyperparams,
)
from vitrapulse.signals import LEAD_ORDER

DEFAULT_BRANCH_CHANNELS = (8, 16, 32, 32)
DEFAULT_JOINT_CHANNELS: tuple[int, ...] = ()
DEFAULT_KERNEL_SIZE = 3
MAX_POOL_BLOCKS = 9


def build_per_lead_stages(
    branch_channels: tuple[int, ...] | list[int],
    joint_channels: tuple[int, ...] | list[int],
    *,
    kernel_size: int,
    batch_norm: bool,
    feature_dropout: float,
) -> tuple[nn.Sequential, nn.Sequential, int]:
    """Validate stage widths and build isolated per-lead and joint conv stages."""
    validate_channel_widths(branch_channels, label="branch_channels")
    validate_channel_widths(joint_channels, allow_empty=True, label="joint_channels")
    if len(branch_channels) + len(joint_channels) > MAX_POOL_BLOCKS:
        raise ValueError(
            f"Expected at most {MAX_POOL_BLOCKS} total blocks for 1000-sample inputs"
        )
    leads = len(LEAD_ORDER)
    branch_blocks: list[nn.Module] = []
    inputs = leads
    for width in branch_channels:
        outputs = leads * width
        branch_blocks.extend(
            conv_block(
                inputs,
                outputs,
                kernel_size,
                groups=leads,
                batch_norm=batch_norm,
                feature_dropout=feature_dropout,
            )
        )
        inputs = outputs

    joint_blocks: list[nn.Module] = []
    for width in joint_channels:
        joint_blocks.extend(
            conv_block(
                inputs,
                width,
                kernel_size,
                groups=1,
                batch_norm=batch_norm,
                feature_dropout=feature_dropout,
            )
        )
        inputs = width
    return nn.Sequential(*branch_blocks), nn.Sequential(*joint_blocks), inputs


class PerLeadCNN(nn.Module):
    """Twelve isolated 1D CNN branches with configurable late or mid cross-lead fusion."""

    architecture = "per-lead-cnn-v1"
    demographic_features = 0

    def __init__(
        self,
        *,
        branch_channels: tuple[int, ...] | list[int] = DEFAULT_BRANCH_CHANNELS,
        joint_channels: tuple[int, ...] | list[int] = DEFAULT_JOINT_CHANNELS,
        kernel_size: int = DEFAULT_KERNEL_SIZE,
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
        self.branches, self.joint, inputs = build_per_lead_stages(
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
            "hidden_features": hidden_features,
            "batch_norm": batch_norm,
            "feature_dropout": float(feature_dropout),
            "classifier_dropout": float(classifier_dropout),
        }
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.project, self.head = build_classifier(
            inputs, hidden_features, classifier_dropout
        )

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        check_signal_input(signal)
        features = self.joint(self.branches(signal))
        pooled = self.pool(features).squeeze(-1)
        return self.head(self.project(pooled))
