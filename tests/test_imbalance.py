from pathlib import Path

import numpy as np

from vitrapulse.data.constants import LABEL_ORDER
from vitrapulse.data.imbalance import (
    build_class_distribution,
    render_class_distribution_report,
    summarize_split,
)
from vitrapulse.data.materialization import ProcessedDataset, ProcessedSplit


def split(targets: list[list[int]], masks: list[list[bool]]) -> ProcessedSplit:
    record_count = len(targets)
    return ProcessedSplit(
        signals=np.empty((record_count, 10, 12), dtype=np.float32),
        targets=np.asarray(targets, dtype=np.uint8),
        target_masks=np.asarray(masks, dtype=np.bool_),
        ecg_ids=np.arange(record_count, dtype=np.int32),
        patient_ids=np.arange(record_count, dtype=np.int32),
        quality_flags=np.zeros((record_count, 5), dtype=np.bool_),
    )


def test_split_summary_distinguishes_masked_values_from_negatives() -> None:
    target_rows = [
        [1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0, 0, 0],
    ]
    mask_rows = [
        [True] * 7,
        [False, True, True, True, True, True, True],
        [True] * 7,
    ]

    summary = summarize_split(split(target_rows, mask_rows))

    assert summary["record_count"] == 3
    assert summary["labels"]["NORM"] == {
        "positive": 1,
        "negative": 1,
        "masked": 1,
        "known": 2,
        "prevalence": 0.5,
        "negative_to_positive_ratio": 1.0,
        "most_common_to_class_ratio": 2.0,
    }
    assert summary["labels"]["MI"]["positive"] == 2
    assert summary["positive_labels_per_record"] == {"1": 2, "2": 1}
    assert summary["label_cardinality"] == 1.33333333


def test_distribution_report_is_deterministic_and_training_focused(
    tmp_path: Path,
) -> None:
    targets = [
        [1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0],
    ]
    masks = [[True] * len(LABEL_ORDER) for _ in targets]
    processed_split = split(targets, masks)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}\n", encoding="utf-8")
    dataset = ProcessedDataset(
        root=tmp_path,
        manifest={
            "processed_target_matrix_sha256": "target-hash",
            "sampling_rate_hz": 100,
        },
        splits={name: processed_split for name in ("train", "validation", "test")},
    )

    first = build_class_distribution(dataset)
    second = build_class_distribution(dataset)
    rendered = render_class_distribution_report(first)

    assert first == second
    assert "## Training distribution" in rendered
    assert "## Validation distribution" in rendered
    assert "## Final-test distribution" in rendered
    assert "Masked" in rendered
    assert "do not use the final-test split" in rendered
    assert rendered.endswith("\n")
