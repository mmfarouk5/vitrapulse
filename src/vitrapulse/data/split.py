"""Official PTB-XL fold assignment and patient-leakage checks."""

from __future__ import annotations

from collections import defaultdict

from vitrapulse.data.constants import TEST_FOLDS, TRAIN_FOLDS, VALIDATION_FOLDS
from vitrapulse.data.errors import DatasetValidationError, PatientLeakageError
from vitrapulse.data.records import PtbxlRecord


def split_name(strat_fold: int) -> str:
    """Map the official PTB-XL fold to train, validation, or test."""
    if strat_fold in TRAIN_FOLDS:
        return "train"
    if strat_fold in VALIDATION_FOLDS:
        return "validation"
    if strat_fold in TEST_FOLDS:
        return "test"
    raise DatasetValidationError(f"Unsupported strat_fold: {strat_fold}")


def verify_patient_separation(records: tuple[PtbxlRecord, ...]) -> None:
    """Fail if any patient crosses train, validation, or test boundaries."""
    patient_splits: dict[int, set[str]] = defaultdict(set)
    for record in records:
        patient_splits[record.patient_id].add(split_name(record.strat_fold))
    leaking = {
        patient_id: sorted(splits)
        for patient_id, splits in patient_splits.items()
        if len(splits) > 1
    }
    if leaking:
        preview = sorted(leaking.items())[:10]
        raise PatientLeakageError(f"Patients span multiple data splits: {preview}")
