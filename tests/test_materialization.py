from pathlib import Path

import numpy as np
import pytest

from vitrapulse.data.constants import EXPECTED_LEADS, LABEL_ORDER
from vitrapulse.data.materialization import (
    load_processed_dataset,
    materialize_processed_dataset,
)
from vitrapulse.data.pipeline import DatasetBundle
from vitrapulse.data.records import LabeledRecord, PtbxlRecord, TargetResult
from vitrapulse.data.signals import SignalQualityResult


def labeled_record(ecg_id: int, patient_id: int, fold: int) -> LabeledRecord:
    values = (1, 0, 0, 0, 0, 0, 0) if ecg_id == 1 else (0, 1, 0, 0, 0, 0, 0)
    record = PtbxlRecord(
        ecg_id=ecg_id,
        patient_id=patient_id,
        strat_fold=fold,
        annotations={"NORM" if ecg_id == 1 else "IMI": 100.0},
        filename_lr=f"records100/{ecg_id}_lr",
        filename_hr=f"records500/{ecg_id}_hr",
        quality_metadata={"static_noise": "V1" if ecg_id == 2 else ""},
    )
    target = TargetResult(
        values=values,
        mask=(True,) * len(LABEL_ORDER),
        diagnostic_codes=("NORM" if ecg_id == 1 else "IMI",),
        ignored_non_diagnostic_codes=(),
        unknown_likelihood_codes=(),
        norm_conflict=False,
        exclusion_reason=None,
    )
    return LabeledRecord(record=record, target=target)


def bundle() -> DatasetBundle:
    included = (
        labeled_record(1, 10, 1),
        labeled_record(2, 20, 9),
        labeled_record(3, 30, 10),
    )
    return DatasetBundle(
        records=tuple(item.record for item in included),
        included=included,
        excluded=(),
        statements={},
        mapping_entries=(),
        mapping={},
        provenance={"dataset_version": "1.0.3", "mapping_version": "test"},
    )


def fake_load_signal(
    record: PtbxlRecord,
    *,
    data_dir: Path,
    sampling_rate: int,
    preprocess: bool,
    require_quality: bool,
) -> tuple[np.ndarray, SignalQualityResult]:
    del data_dir, preprocess, require_quality
    signal = np.full(
        (sampling_rate * 10, len(EXPECTED_LEADS)),
        fill_value=record.ecg_id,
        dtype=np.float32,
    )
    return signal, SignalQualityResult(passed=True, issues=())


def test_materialized_dataset_round_trips_and_is_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("vitrapulse.data.materialization.load_signal", fake_load_signal)
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"

    first_manifest = materialize_processed_dataset(
        bundle(), data_dir=tmp_path, output_dir=first_root
    )
    second_manifest = materialize_processed_dataset(
        bundle(), data_dir=tmp_path, output_dir=second_root
    )
    processed = load_processed_dataset(first_root, verify_hashes=True)

    assert first_manifest == second_manifest
    assert first_manifest["label_order"] == list(LABEL_ORDER)
    assert first_manifest["lead_order"] == list(EXPECTED_LEADS)
    assert first_manifest["signal_quality_exclusions"]["count"] == 0
    assert {name: len(split) for name, split in processed.splits.items()} == {
        "train": 1,
        "validation": 1,
        "test": 1,
    }
    assert isinstance(processed.splits["train"].signals, np.memmap)
    assert processed.splits["train"].signals.shape == (1, 1000, 12)
    assert processed.splits["train"].signals.dtype == np.float32
    assert processed.splits["train"].targets[0].tolist() == [1, 0, 0, 0, 0, 0, 0]
    assert processed.splits["validation"].quality_flags[0].any()


def test_materialization_requires_explicit_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("vitrapulse.data.materialization.load_signal", fake_load_signal)
    output = tmp_path / "processed"
    materialize_processed_dataset(bundle(), data_dir=tmp_path, output_dir=output)

    with pytest.raises(FileExistsError, match="--overwrite"):
        materialize_processed_dataset(bundle(), data_dir=tmp_path, output_dir=output)

    manifest = materialize_processed_dataset(
        bundle(), data_dir=tmp_path, output_dir=output, overwrite=True
    )
    assert manifest["splits"]["train"]["count"] == 1


def test_failed_signal_quality_is_an_explicit_processed_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def load_with_one_failure(
        record: PtbxlRecord,
        *,
        data_dir: Path,
        sampling_rate: int,
        preprocess: bool,
        require_quality: bool,
    ) -> tuple[np.ndarray, SignalQualityResult]:
        signal, _ = fake_load_signal(
            record,
            data_dir=data_dir,
            sampling_rate=sampling_rate,
            preprocess=preprocess,
            require_quality=require_quality,
        )
        quality = SignalQualityResult(
            passed=record.ecg_id != 2,
            issues=() if record.ecg_id != 2 else ("flatline_lead",),
        )
        return signal, quality

    monkeypatch.setattr(
        "vitrapulse.data.materialization.load_signal", load_with_one_failure
    )

    manifest = materialize_processed_dataset(
        bundle(), data_dir=tmp_path, output_dir=tmp_path / "processed"
    )
    processed = load_processed_dataset(tmp_path / "processed", verify_hashes=True)

    assert manifest["signal_quality_exclusions"] == {
        "count": 1,
        "issue_counts": {"flatline_lead": 1},
        "records": [{"ecg_id": 2, "split": "validation", "issues": ["flatline_lead"]}],
    }
    assert len(processed.splits["validation"]) == 0
