from pathlib import Path

import numpy as np
import torch

from vitrapulse.data.ptbxl import sha256_file
from vitrapulse.data.signals import Normalization
from vitrapulse.model import EcgCnn
from vitrapulse.service.explanations import attribution
from vitrapulse.serving import Package


def test_untrained_explanations_align_and_reproduce(tmp_path: Path) -> None:
    torch.save(EcgCnn().state_dict(), tmp_path / "checkpoint.pt")
    package = Package(
        tmp_path,
        "digest",
        "untrained",
        sha256_file(tmp_path / "checkpoint.pt"),
        "frozen",
        "fixture",
        "raw",
        Normalization((0.0,) * 12, (1.0,) * 12, (1.0,) * 12),
        (0.5,) * 7,
        (1,),
    )
    trace = np.tile(np.sin(np.arange(1000) / 15), (12, 1))
    for method, shape in (
        ("grad-cam", (1, 1000)),
        ("integrated-gradients", (12, 1000)),
    ):
        if method == "grad-cam":
            current = attribution(package, trace, "MI", "grad-cam")
            repeat = attribution(package, trace, "MI", "grad-cam")
        else:
            current = attribution(package, trace, "MI", "integrated-gradients", steps=4)
            repeat = attribution(package, trace, "MI", "integrated-gradients", steps=4)
        assert np.asarray(current).shape == shape
        np.testing.assert_allclose(current, repeat)
