"""Measure and report seven-label imbalance from processed PTB-XL arrays."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vitrapulse.data.constants import LABEL_ORDER
from vitrapulse.data.materialization import (
    ProcessedDataset,
    ProcessedSplit,
    load_processed_dataset,
)
from vitrapulse.data.provenance import sha256_file

SPLIT_ORDER = ("train", "validation", "test")


def _summarize_arrays(targets: np.ndarray, target_masks: np.ndarray) -> dict[str, Any]:
    if targets.shape != target_masks.shape:
        raise ValueError("Targets and masks must have identical shapes")
    if targets.ndim != 2 or targets.shape[1] != len(LABEL_ORDER):
        raise ValueError("Targets must have shape (records, 7)")

    observed_positive = np.logical_and(targets == 1, target_masks)
    positive_counts = observed_positive.sum(axis=0, dtype=np.int64)
    known_counts = target_masks.sum(axis=0, dtype=np.int64)
    negative_counts = known_counts - positive_counts
    masked_counts = targets.shape[0] - known_counts
    maximum_positive = int(positive_counts.max(initial=0))

    labels: dict[str, dict[str, float | int | None]] = {}
    for index, label in enumerate(LABEL_ORDER):
        positive = int(positive_counts[index])
        negative = int(negative_counts[index])
        known = int(known_counts[index])
        labels[label] = {
            "positive": positive,
            "negative": negative,
            "masked": int(masked_counts[index]),
            "known": known,
            "prevalence": round(positive / known, 8) if known else 0.0,
            "negative_to_positive_ratio": (
                round(negative / positive, 4) if positive else None
            ),
            "most_common_to_class_ratio": (
                round(maximum_positive / positive, 4) if positive else None
            ),
        }

    positives_per_record = observed_positive.sum(axis=1, dtype=np.int64)
    histogram = np.bincount(positives_per_record, minlength=len(LABEL_ORDER) + 1)
    record_count = int(targets.shape[0])
    cardinality = (
        float(positives_per_record.mean(dtype=np.float64)) if record_count else 0.0
    )
    nonzero_support = [int(value) for value in positive_counts if value > 0]
    support_ratio = (
        round(max(nonzero_support) / min(nonzero_support), 4)
        if nonzero_support
        else None
    )
    return {
        "record_count": record_count,
        "labels": labels,
        "label_cardinality": round(cardinality, 8),
        "label_density": round(cardinality / len(LABEL_ORDER), 8),
        "positive_labels_per_record": {
            str(count): int(frequency)
            for count, frequency in enumerate(histogram)
            if frequency
        },
        "most_to_least_positive_support_ratio": support_ratio,
    }


def summarize_split(split: ProcessedSplit) -> dict[str, Any]:
    """Summarize one processed split without loading waveform data."""
    return _summarize_arrays(split.targets, split.target_masks)


def build_class_distribution(dataset: ProcessedDataset) -> dict[str, Any]:
    """Build deterministic per-split and overall imbalance measurements."""
    split_summaries = {
        name: summarize_split(dataset.splits[name]) for name in SPLIT_ORDER
    }
    all_targets = np.concatenate(
        [dataset.splits[name].targets for name in SPLIT_ORDER], axis=0
    )
    all_masks = np.concatenate(
        [dataset.splits[name].target_masks for name in SPLIT_ORDER], axis=0
    )
    return {
        "schema_version": "1.0",
        "processed_manifest_sha256": sha256_file(dataset.root / "manifest.json"),
        "processed_target_matrix_sha256": dataset.manifest[
            "processed_target_matrix_sha256"
        ],
        "sampling_rate_hz": dataset.manifest["sampling_rate_hz"],
        "label_order": list(LABEL_ORDER),
        "splits": split_summaries,
        "overall": _summarize_arrays(all_targets, all_masks),
    }


def _distribution_bar(prevalence: float, maximum: float, width: int = 20) -> str:
    filled = round(width * prevalence / maximum) if maximum else 0
    return "█" * filled + "░" * (width - filled)


def _format_ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{float(value):.2f}:1"


def _distribution_table(summary: dict[str, Any]) -> str:
    maximum_prevalence = max(
        float(details["prevalence"]) for details in summary["labels"].values()
    )
    lines = [
        "| Class | Positive | Negative | Masked | Prevalence | Negative:positive | Relative prevalence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for label in LABEL_ORDER:
        details = summary["labels"][label]
        prevalence = float(details["prevalence"])
        lines.append(
            "| "
            f"{label} | {details['positive']:,} | {details['negative']:,} | "
            f"{details['masked']:,} | {prevalence:.2%} | "
            f"{_format_ratio(details['negative_to_positive_ratio'])} | "
            f"{_distribution_bar(prevalence, maximum_prevalence)} |"
        )
    return "\n".join(lines)


def _cardinality_table(summary: dict[str, Any]) -> str:
    record_count = int(summary["record_count"])
    lines = [
        "| Positive labels per ECG | ECG count | Share |",
        "| ---: | ---: | ---: |",
    ]
    for count, frequency in summary["positive_labels_per_record"].items():
        share = int(frequency) / record_count if record_count else 0.0
        lines.append(f"| {count} | {int(frequency):,} | {share:.2%} |")
    return "\n".join(lines)


def render_class_distribution_report(distribution: dict[str, Any]) -> str:
    """Render a human-readable, deterministic Markdown report."""
    train = distribution["splits"]["train"]
    train_labels = train["labels"]
    most_common = max(LABEL_ORDER, key=lambda label: train_labels[label]["positive"])
    least_common = min(LABEL_ORDER, key=lambda label: train_labels[label]["positive"])
    masked_total = sum(int(details["masked"]) for details in train_labels.values())

    sections = [
        "# PTB-XL seven-label class-distribution report",
        "",
        "## Scope",
        "",
        (
            "This report measures class imbalance in the model-ready, "
            "quality-validated PTB-XL arrays used by VP-02. Counts come from target "
            "masks and targets in the processed artifact, not from the earlier "
            "metadata-only population."
        ),
        "",
        f"- Sampling rate: {distribution['sampling_rate_hz']} Hz",
        f"- Label order: `{', '.join(distribution['label_order'])}`",
        f"- Processed manifest SHA-256: `{distribution['processed_manifest_sha256']}`",
        f"- Processed target SHA-256: `{distribution['processed_target_matrix_sha256']}`",
        "",
        "## Executive summary",
        "",
        f"- Training records: {train['record_count']:,}",
        (
            f"- Most frequent training label: **{most_common}** "
            f"({train_labels[most_common]['positive']:,} positives; "
            f"{float(train_labels[most_common]['prevalence']):.2%} prevalence)"
        ),
        (
            f"- Least frequent training label: **{least_common}** "
            f"({train_labels[least_common]['positive']:,} positives; "
            f"{float(train_labels[least_common]['prevalence']):.2%} prevalence)"
        ),
        (
            "- Most-to-least positive support ratio: "
            f"**{float(train['most_to_least_positive_support_ratio']):.2f}:1**"
        ),
        (
            f"- Masked training label cells: {masked_total:,}; these are excluded "
            "from both positive and negative counts."
        ),
        f"- Mean positive labels per training ECG: {float(train['label_cardinality']):.3f}",
        f"- Training label density: {float(train['label_density']):.2%}",
        "",
        (
            "The evidence confirms meaningful class imbalance. It does not by "
            "itself select class weights, resampling, focal loss, or thresholds; "
            "those choices must be compared on the fixed validation split and "
            "evaluated per label."
        ),
        "",
        "## Measurement definitions",
        "",
        "- **Positive:** target is 1 and its mask is observed.",
        "- **Negative:** target is 0 and its mask is observed.",
        "- **Masked:** unknown or conflicting target; never counted as negative.",
        "- **Prevalence:** positive / (positive + negative).",
        "- **Negative:positive:** observed negatives per observed positive.",
        "- **Cardinality:** mean number of observed positive labels per ECG.",
        "- **Density:** cardinality divided by seven target labels.",
    ]

    for name, title in (
        ("train", "Training distribution"),
        ("validation", "Validation distribution"),
        ("test", "Final-test distribution"),
    ):
        summary = distribution["splits"][name]
        sections.extend(
            [
                "",
                f"## {title}",
                "",
                f"Records: {summary['record_count']:,}",
                "",
                _distribution_table(summary),
            ]
        )

    sections.extend(
        [
            "",
            "## Overall processed distribution",
            "",
            f"Records: {distribution['overall']['record_count']:,}",
            "",
            _distribution_table(distribution["overall"]),
            "",
            "## Multi-label cardinality",
            "",
            (
                "Training split distribution of the number of observed positive "
                "labels per ECG:"
            ),
            "",
            _cardinality_table(train),
            "",
            "## Modeling implications for VP-02",
            "",
            "- Use masked binary loss so unknown/conflicting cells contribute no loss.",
            (
                "- Report per-label AUROC and Macro-AUROC; aggregate metrics alone "
                "can hide weak performance on lower-support classes."
            ),
            "- Estimate any class weights from the training split only.",
            (
                "- Select weighting, sampling, loss, and thresholds with validation "
                "data; do not use the final-test split for those decisions."
            ),
            (
                "- Keep the unmodified distribution as the baseline when comparing "
                "imbalance mitigations."
            ),
            "",
        ]
    )
    return "\n".join(sections)


def write_class_distribution_report(
    dataset: ProcessedDataset, output_path: Path
) -> dict[str, Any]:
    """Calculate and write the processed class-distribution report."""
    distribution = build_class_distribution(dataset)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        render_class_distribution_report(distribution), encoding="utf-8"
    )
    return distribution


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vitrapulse-class-report",
        description="Measure class imbalance in processed PTB-XL targets.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        required=True,
        help="Model-ready PTB-XL artifact root",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/data/class_distribution_report.md"),
        help="Markdown report path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dataset = load_processed_dataset(args.processed_dir)
    distribution = write_class_distribution_report(dataset, args.output)
    train = distribution["splits"]["train"]
    print(
        f"Wrote {args.output} from {train['record_count']} training records "
        f"and {distribution['overall']['record_count']} total records"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
