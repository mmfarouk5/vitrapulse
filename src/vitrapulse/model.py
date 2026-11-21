"""PyTorch CNN and the masked loss shared by the experiment commands."""

import itertools
from typing import cast

from torch import Tensor, nn
from torch.nn import functional as F

from vitrapulse.data.ptbxl import LEAD_ORDER
from vitrapulse.labels.mapping import LABEL_ORDER


class EcgCnn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        widths = (len(LEAD_ORDER), 32, 64, 128)
        self.features = nn.Sequential(
            *(
                nn.Sequential(
                    nn.Conv1d(in_channels, out_channels, kernel_size=7, padding=3),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(),
                    nn.MaxPool1d(2),
                )
                for in_channels, out_channels in itertools.pairwise(widths)
            )
        )
        self.classifier = nn.Linear(widths[-1], len(LABEL_ORDER))

    def forward(self, waves: Tensor) -> Tensor:
        return cast(Tensor, self.classifier(self.features(waves).mean(dim=-1)))


def masked_bce(logits: Tensor, targets: Tensor, mask: Tensor) -> Tensor:
    """Compute BCE only on known labels, including batches with no known labels."""
    known_logits = logits[mask]
    if known_logits.numel() == 0:
        return known_logits.sum()
    return F.binary_cross_entropy_with_logits(known_logits, targets[mask])
