import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from vitrapulse.data.ptbxl import LEAD_ORDER, sha256_file
from vitrapulse.data.signals import Normalization
from vitrapulse.export import export_package
from vitrapulse.labels.mapping import LABEL_ORDER, MAPPING_VERSION
from vitrapulse.model import EcgCnn
from vitrapulse.serving import OnnxScorer, flags_at_thresholds, load_package


def test_threshold_equality_and_invalid_scores() -> None:
    scores = np.asarray([[0.49, 0.5, 0.51, 0.0, 1.0, 0.5, 0.1]])
    assert flags_at_thresholds(scores, (0.5,) * 7).tolist() == [
        [False, True, True, False, True, True, False]
    ]
    with pytest.raises(ValueError, match="Invalid"):
        flags_at_thresholds(np.zeros((1, 6)), (0.5,) * 7)


@pytest.mark.integration
def test_untrained_package_export_and_checksum(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    manifest = cache / "cache.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "class_order": LABEL_ORDER,
                "lead_order": LEAD_ORDER,
                "rate": 100,
                "variant": "raw",
                "normalization_fit_split": "train",
                "mapping_version": MAPPING_VERSION,
                "normalization": asdict(
                    Normalization((0.0,) * 12, (1.0,) * 12, (1.0,) * 12)
                ),
                "files": {
                    f"{split}-{array}.npy": "x"
                    for split in ("train", "validation", "test")
                    for array in (
                        "signals",
                        "targets",
                        "mask",
                        "patient_ids",
                        "ecg_ids",
                    )
                },
                "preprocessing_sha256": "prep",
                "target_manifest_sha256": "target",
                "import_sha256": "import",
            }
        )
    )
    run = tmp_path / "run"
    run.mkdir()
    torch.save(EcgCnn().state_dict(), run / "checkpoint.pt")
    metadata = {
        "cache_sha256": sha256_file(manifest),
        "checkpoint_sha256": sha256_file(run / "checkpoint.pt"),
        "run_id": "untrained-test",
        "class_order": LABEL_ORDER,
        "commit": "test",
    }
    (run / "run.json").write_text(json.dumps(metadata))
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({**metadata, "thresholds": [0.0] * 7}))
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps({"batch_sizes": [1, 2], "score_atol": 1e-5, "approval": "unit test"})
    )
    workload = tmp_path / "workload.npy"
    np.save(workload, np.zeros((2, 12, 1000)))
    destination = tmp_path / "package"
    digest = export_package(
        cache, run, frozen, policy, workload, destination, version="untrained-test"
    )
    package = load_package(destination, digest)
    scorer = OnnxScorer(package)
    scores = scorer.scores([np.zeros((12, 1000))])
    assert scores.shape == (1, 7)
    assert flags_at_thresholds(scores, package.thresholds).all()
    with pytest.raises(ValueError, match="batch"):
        scorer.scores([])
    (destination / "model.onnx").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_package(destination, digest)
