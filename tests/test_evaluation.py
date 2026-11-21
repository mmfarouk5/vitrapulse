import json
from pathlib import Path

import numpy as np
import pytest

from vitrapulse.evaluation import (
    Predictions,
    calculate_metrics,
    compare,
    f1_thresholds,
    patient_groups,
)


def _predictions() -> Predictions:
    patients = np.repeat(np.arange(40, dtype=np.int64), 2)
    ecgs = np.arange(len(patients), dtype=np.int64)
    targets = np.tile((ecgs % 2)[:, None], (1, 7)).astype(np.uint8)
    known = np.ones_like(targets, dtype=bool)
    known[0, 1] = False
    scores = np.where(targets == 1, 0.75, 0.25)
    scores[0, 1] = 1
    return Predictions(scores, targets, known, patients, ecgs)


def test_metrics_and_thresholds_preserve_masks_and_ties() -> None:
    data = _predictions()
    values = f1_thresholds(data)
    assert values == (0.75,) * 7
    report = calculate_metrics(data, values)
    assert report["macro_auroc"] == 1
    assert report["macro_average_precision"] == 1
    no_positives = data.take(data.targets[:, 0] == 0)
    assert calculate_metrics(no_positives, values)["macro_auroc"] is None
    with pytest.raises(ValueError, match="both outcomes"):
        f1_thresholds(no_positives)


def test_matched_patient_groups_and_immutable_freeze(tmp_path: Path) -> None:
    data = _predictions()
    groups = patient_groups(data, 7, 2)
    assert set(data.patients[groups == 0]).isdisjoint(data.patients[groups == 1])
    paths = []
    for name, scores in (("baseline", 1 - data.scores), ("candidate", data.scores)):
        path = tmp_path / f"{name}.npz"
        paths.append(path)
        np.savez_compressed(
            path,
            **{**vars(data), "scores": scores},
            metadata=json.dumps(
                {
                    "run_id": name,
                    "split": "validation",
                    "import_sha256": "source",
                    "targets_sha256": "target",
                    "checkpoint_sha256": name,
                    "cache_sha256": name,
                }
            ),
        )
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "approval": "synthetic-test",
                "comparator_run_id": "baseline",
                "macro_auroc_floor": 0.8,
            }
        )
    )
    output = tmp_path / "result"
    digest = compare(paths, output, seed=7, quality=policy)
    assert compare(paths, output, seed=7, quality=policy) == digest
    frozen = json.loads((output / "frozen.json").read_bytes())
    assert frozen["run_id"] == "candidate"
    assert frozen["thresholds"] == [0.75] * 7
    assert json.loads((output / "development.json").read_bytes())["matched_ecgs"] == 80
    with pytest.raises(ValueError, match="comparator"):
        compare(paths[1:], tmp_path / "bad", seed=7, quality=policy)
