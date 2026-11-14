import pytest

from vitrapulse.data.errors import PatientLeakageError
from vitrapulse.data.records import PtbxlRecord
from vitrapulse.data.split import split_name, verify_patient_separation


def record(ecg_id: int, patient_id: int, fold: int) -> PtbxlRecord:
    return PtbxlRecord(
        ecg_id=ecg_id,
        patient_id=patient_id,
        strat_fold=fold,
        annotations={"NORM": 100.0},
        filename_lr=f"records100/{ecg_id}_lr",
        filename_hr=f"records500/{ecg_id}_hr",
        quality_metadata={},
    )


def test_official_fold_assignment() -> None:
    assert {split_name(fold) for fold in range(1, 9)} == {"train"}
    assert split_name(9) == "validation"
    assert split_name(10) == "test"


def test_patient_may_repeat_within_one_split() -> None:
    verify_patient_separation((record(1, 10, 1), record(2, 10, 8)))


def test_patient_crossing_split_boundary_is_rejected() -> None:
    records = (record(1, 10, 8), record(2, 10, 9))

    with pytest.raises(PatientLeakageError, match="Patients span"):
        verify_patient_separation(records)
