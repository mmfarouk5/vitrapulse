"""PTB-XL metadata parsing and deterministic target construction."""

from __future__ import annotations

import ast
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vitrapulse.data.constants import LABEL_ORDER
from vitrapulse.data.errors import DatasetValidationError
from vitrapulse.data.mapping import ScpStatement

QUALITY_METADATA_FIELDS = (
    "baseline_drift",
    "static_noise",
    "burst_noise",
    "electrodes_problems",
    "pacemaker",
)


@dataclass(frozen=True, slots=True)
class PtbxlRecord:
    """Metadata required by the reproducible data pipeline."""

    ecg_id: int
    patient_id: int
    strat_fold: int
    annotations: dict[str, float]
    filename_lr: str
    filename_hr: str
    quality_metadata: dict[str, str]


@dataclass(frozen=True, slots=True)
class TargetResult:
    """Seven-label values, observation mask, and audit information."""

    values: tuple[int, ...]
    mask: tuple[bool, ...]
    diagnostic_codes: tuple[str, ...]
    ignored_non_diagnostic_codes: tuple[str, ...]
    unknown_likelihood_codes: tuple[str, ...]
    norm_conflict: bool
    exclusion_reason: str | None


@dataclass(frozen=True, slots=True)
class LabeledRecord:
    """A PTB-XL record paired with its deterministic target contract."""

    record: PtbxlRecord
    target: TargetResult


def _required(row: dict[str, str], field: str, row_number: int) -> str:
    value = (row.get(field) or "").strip()
    if not value:
        raise DatasetValidationError(
            f"Missing required field {field!r} on metadata row {row_number}"
        )
    return value


def _integer_identifier(value: str, field: str, row_number: int) -> int:
    try:
        number = float(value)
    except ValueError as error:
        raise DatasetValidationError(
            f"Invalid {field} {value!r} on metadata row {row_number}"
        ) from error
    if not math.isfinite(number) or not number.is_integer():
        raise DatasetValidationError(
            f"Invalid {field} {value!r} on metadata row {row_number}"
        )
    return int(number)


def parse_annotations(raw: str, *, ecg_id: int) -> dict[str, float]:
    """Parse the literal annotation dictionary without executing input."""
    if not raw.strip():
        return {}
    try:
        parsed: Any = ast.literal_eval(raw)
    except (SyntaxError, ValueError) as error:
        raise DatasetValidationError(
            f"Invalid scp_codes literal for ECG {ecg_id}"
        ) from error
    if not isinstance(parsed, dict):
        raise DatasetValidationError(f"scp_codes for ECG {ecg_id} is not a mapping")

    annotations: dict[str, float] = {}
    for raw_code, raw_likelihood in parsed.items():
        if not isinstance(raw_code, str) or not raw_code.strip():
            raise DatasetValidationError(
                f"Invalid SCP code {raw_code!r} for ECG {ecg_id}"
            )
        if isinstance(raw_likelihood, bool) or not isinstance(
            raw_likelihood, (int, float)
        ):
            raise DatasetValidationError(
                f"Invalid likelihood for {raw_code} on ECG {ecg_id}"
            )
        likelihood = float(raw_likelihood)
        if not math.isfinite(likelihood) or not 0.0 <= likelihood <= 100.0:
            raise DatasetValidationError(
                f"Likelihood for {raw_code} on ECG {ecg_id} must be 0..100"
            )
        annotations[raw_code.strip()] = likelihood
    return annotations


def load_records(path: Path) -> tuple[PtbxlRecord, ...]:
    """Load PTB-XL metadata with strict identifiers and fold validation."""
    records: list[PtbxlRecord] = []
    seen_ecg_ids: set[int] = set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), start=2):
            ecg_id = _integer_identifier(
                _required(row, "ecg_id", row_number), "ecg_id", row_number
            )
            if ecg_id in seen_ecg_ids:
                raise DatasetValidationError(f"Duplicate ecg_id: {ecg_id}")
            seen_ecg_ids.add(ecg_id)
            patient_id = _integer_identifier(
                _required(row, "patient_id", row_number), "patient_id", row_number
            )
            strat_fold = _integer_identifier(
                _required(row, "strat_fold", row_number), "strat_fold", row_number
            )
            if strat_fold not in range(1, 11):
                raise DatasetValidationError(
                    f"strat_fold must be 1..10 for ECG {ecg_id}, got {strat_fold}"
                )
            records.append(
                PtbxlRecord(
                    ecg_id=ecg_id,
                    patient_id=patient_id,
                    strat_fold=strat_fold,
                    annotations=parse_annotations(
                        row.get("scp_codes", ""), ecg_id=ecg_id
                    ),
                    filename_lr=_required(row, "filename_lr", row_number),
                    filename_hr=_required(row, "filename_hr", row_number),
                    quality_metadata={
                        field: (row.get(field) or "").strip()
                        for field in QUALITY_METADATA_FIELDS
                    },
                )
            )
    if not records:
        raise DatasetValidationError(f"No PTB-XL records found in {path}")
    return tuple(records)


def construct_target(
    annotations: dict[str, float],
    *,
    statements: dict[str, ScpStatement],
    mapping: dict[str, str],
) -> TargetResult:
    """Construct values and masks without collapsing unknowns into negatives.

    Positive likelihoods produce positive targets. A diagnostic statement with
    likelihood zero masks its target unless another positive code supports that
    target. Recognized form/rhythm statements are audited but do not enter the
    diagnostic target. Unknown source codes fail closed.

    If NORM co-occurs with any abnormal target, abnormal labels are preserved
    and NORM is masked as conflicting rather than treated as positive/negative.
    Records with no positive seven-label diagnosis are explicitly excluded.
    """
    if not annotations:
        return TargetResult(
            values=(0,) * len(LABEL_ORDER),
            mask=(False,) * len(LABEL_ORDER),
            diagnostic_codes=(),
            ignored_non_diagnostic_codes=(),
            unknown_likelihood_codes=(),
            norm_conflict=False,
            exclusion_reason="empty_annotations",
        )

    unknown_codes = sorted(set(annotations) - statements.keys())
    if unknown_codes:
        raise DatasetValidationError(
            f"Unknown SCP annotation codes: {', '.join(unknown_codes)}"
        )

    positives: set[str] = set()
    unknown_labels: set[str] = set()
    diagnostic_codes: list[str] = []
    ignored_codes: list[str] = []
    unknown_likelihood_codes: list[str] = []
    for code in sorted(annotations):
        statement = statements[code]
        if not statement.diagnostic:
            ignored_codes.append(code)
            continue
        target_label = mapping.get(code)
        if target_label is None:
            raise DatasetValidationError(
                f"Diagnostic SCP code {code} is not covered by the mapping"
            )
        diagnostic_codes.append(code)
        if annotations[code] > 0.0:
            positives.add(target_label)
        else:
            unknown_labels.add(target_label)
            unknown_likelihood_codes.append(code)

    values = [int(label in positives) for label in LABEL_ORDER]
    mask = [True] * len(LABEL_ORDER)
    for label in unknown_labels - positives:
        mask[LABEL_ORDER.index(label)] = False

    norm_conflict = "NORM" in positives and bool(positives - {"NORM"})
    if norm_conflict:
        norm_index = LABEL_ORDER.index("NORM")
        values[norm_index] = 0
        mask[norm_index] = False

    exclusion_reason = None
    if not positives:
        exclusion_reason = "no_positive_diagnostic_label"
        mask = [False] * len(LABEL_ORDER)

    return TargetResult(
        values=tuple(values),
        mask=tuple(mask),
        diagnostic_codes=tuple(diagnostic_codes),
        ignored_non_diagnostic_codes=tuple(ignored_codes),
        unknown_likelihood_codes=tuple(unknown_likelihood_codes),
        norm_conflict=norm_conflict,
        exclusion_reason=exclusion_reason,
    )
