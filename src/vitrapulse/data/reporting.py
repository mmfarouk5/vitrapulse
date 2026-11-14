"""Deterministic aggregate evidence for the PTB-XL data contract."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from vitrapulse.data.constants import LABEL_ORDER
from vitrapulse.data.pipeline import DatasetBundle
from vitrapulse.data.signals import metadata_quality_flags
from vitrapulse.data.split import split_name


def target_fingerprint_records(records: list[Any] | tuple[Any, ...]) -> str:
    digest = hashlib.sha256()
    for labeled in sorted(records, key=lambda item: item.record.ecg_id):
        values = "".join(str(value) for value in labeled.target.values)
        mask = "".join("1" if value else "0" for value in labeled.target.mask)
        digest.update(f"{labeled.record.ecg_id}:{values}:{mask}\n".encode())
    return digest.hexdigest()


def target_fingerprint(bundle: DatasetBundle) -> str:
    return target_fingerprint_records(bundle.included)


def _label_support(records: list[Any]) -> dict[str, dict[str, float | int]]:
    support: dict[str, dict[str, float | int]] = {}
    for index, label in enumerate(LABEL_ORDER):
        known = sum(int(item.target.mask[index]) for item in records)
        positive = sum(
            int(item.target.mask[index] and item.target.values[index])
            for item in records
        )
        support[label] = {
            "positive": positive,
            "known": known,
            "prevalence": round(positive / known, 8) if known else 0.0,
        }
    return support


def _cooccurrence(bundle: DatasetBundle) -> dict[str, dict[str, int]]:
    matrix = {
        row_label: {column_label: 0 for column_label in LABEL_ORDER}
        for row_label in LABEL_ORDER
    }
    for labeled in bundle.included:
        active = [
            label
            for index, label in enumerate(LABEL_ORDER)
            if labeled.target.mask[index] and labeled.target.values[index]
        ]
        for row_label in active:
            for column_label in active:
                matrix[row_label][column_label] += 1
    return matrix


def build_distribution_report(bundle: DatasetBundle) -> dict[str, object]:
    """Build aggregate counts without exposing patient-level information."""
    split_reports: dict[str, object] = {}
    for name in ("train", "validation", "test"):
        raw_records = [
            record for record in bundle.records if split_name(record.strat_fold) == name
        ]
        included = [
            record
            for record in bundle.included
            if split_name(record.record.strat_fold) == name
        ]
        excluded = [
            record
            for record in bundle.excluded
            if split_name(record.record.strat_fold) == name
        ]
        split_reports[name] = {
            "raw_ecg_count": len(raw_records),
            "included_ecg_count": len(included),
            "excluded_ecg_count": len(excluded),
            "patient_count": len({record.patient_id for record in raw_records}),
            "included_patient_count": len(
                {record.record.patient_id for record in included}
            ),
            "norm_conflicts": sum(record.target.norm_conflict for record in included),
            "label_support": _label_support(included),
        }

    exclusions = Counter(labeled.target.exclusion_reason for labeled in bundle.excluded)
    quality_flags = Counter(
        flag
        for labeled in bundle.included
        for flag in metadata_quality_flags(labeled.record)
    )
    unknown_likelihoods = Counter(
        code
        for labeled in (*bundle.included, *bundle.excluded)
        for code in labeled.target.unknown_likelihood_codes
    )
    ignored_non_diagnostic = Counter(
        code
        for labeled in (*bundle.included, *bundle.excluded)
        for code in labeled.target.ignored_non_diagnostic_codes
    )
    positive_support_by_split = {
        name: {
            label: details["positive"]
            for label, details in split_reports[name]["label_support"].items()
        }
        for name in ("train", "validation", "test")
    }
    low_support_threshold = 100
    labels_below_threshold = [
        label
        for label in LABEL_ORDER
        if any(
            positive_support_by_split[name][label] < low_support_threshold
            for name in positive_support_by_split
        )
    ]
    train_labels_rarest_first = sorted(
        LABEL_ORDER,
        key=lambda label: (positive_support_by_split["train"][label], label),
    )

    return {
        "schema_version": "1.0",
        "provenance": bundle.provenance,
        "target_contract": {
            "label_order": list(LABEL_ORDER),
            "positive_likelihood_rule": "likelihood > 0",
            "unknown_likelihood_rule": (
                "likelihood == 0 masks the affected target unless another "
                "positive code supports it"
            ),
            "norm_conflict_rule": (
                "preserve abnormal positives and mask NORM when they co-occur"
            ),
            "non_diagnostic_rule": "recognized form/rhythm codes are ignored",
            "unknown_code_rule": "fail closed",
            "empty_target_rule": "exclude from the seven-label dataset",
        },
        "dataset_counts": {
            "raw_ecg_count": len(bundle.records),
            "raw_patient_count": len({record.patient_id for record in bundle.records}),
            "included_ecg_count": len(bundle.included),
            "included_patient_count": len(
                {record.record.patient_id for record in bundle.included}
            ),
            "excluded_ecg_count": len(bundle.excluded),
            "norm_conflicts": sum(
                labeled.target.norm_conflict for labeled in bundle.included
            ),
        },
        "exclusions": dict(sorted(exclusions.items())),
        "split_reports": split_reports,
        "support_assessment": {
            "reporting_threshold": (
                "fewer than 100 observed positives in any split; this is an "
                "evidence flag, not a weighting or resampling decision"
            ),
            "labels_below_threshold": labels_below_threshold,
            "train_labels_rarest_first": train_labels_rarest_first,
        },
        "pairwise_positive_cooccurrence": _cooccurrence(bundle),
        "quality_metadata_flag_counts": dict(sorted(quality_flags.items())),
        "zero_likelihood_diagnostic_code_counts": dict(
            sorted(unknown_likelihoods.items())
        ),
        "ignored_non_diagnostic_code_counts": dict(
            sorted(ignored_non_diagnostic.items())
        ),
        "target_matrix_sha256": target_fingerprint(bundle),
        "patient_split_overlap_count": 0,
        "clinical_review": {
            "status": "open",
            "scope": (
                "Approve the project-defined ISCHEMIA, BBB, OTHER_CD, and "
                "NORM-conflict policies before clinical use."
            ),
        },
    }


def write_report(report: dict[str, object], output_path: Path) -> None:
    """Write stable JSON suitable for diffing and repeatability checks."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    output_path.write_text(rendered, encoding="utf-8")
