"""Build and load versioned, paired PTB-XL preprocessing variants."""

import csv
import json
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, dataclass, field
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Final, Literal, TypedDict, cast

import numpy as np
import scipy  # type: ignore[import-untyped]

from vitrapulse.data.artifacts import json_bytes, publish_artifact
from vitrapulse.data.ptbxl import (
    LEAD_ORDER,
    EcgEntry,
    SourceFile,
    load_import_manifest,
    read_waveform,
    resolve_source_file,
    verify_source_file,
)
from vitrapulse.data.signals import (
    FILTERS,
    QUALITY,
    Normalization,
    Signal,
    filter_trace,
    quality_flags,
    spectral_powers,
    validate_trace,
)
from vitrapulse.data.targets import (
    FOLDS,
    Split,
    SplitRow,
    TargetRow,
    class_counts,
    load_targets,
)
from vitrapulse.data.workers import DEFAULT_WORKERS, ordered_map
from vitrapulse.logging import Progress, configure_logging, operation

type Variant = Literal["raw", "filtered", "quality-screened"]
VARIANTS: Final[tuple[Variant, ...]] = ("raw", "filtered", "quality-screened")
RATES: Final = (100, 500)
SEVERE_RULES: Final = ("all_leads_flat",)
PREPROCESSING_VERSION: Final = "vp-preprocessing-v1"
# Populate together in a new version once the clinical and signal leads sign off.
APPROVED_SEVERE_RULES: Final[tuple[str, ...]] = ()
QUALITY_APPROVAL: Final[str | None] = None


class QualityRow(TypedDict):
    by_rate: dict[str, dict[str, list[str]]]
    source_flags: list[str]
    screened_exclusion_reasons: list[str]


def _settings() -> dict[str, object]:
    return {
        "version": PREPROCESSING_VERSION,
        "variants": {
            "raw": "WFDB physical mV",
            "filtered": "band-pass in physical mV",
            "quality-screened": "same band-pass, with approved severe paired exclusions",
        },
        "filter": {str(rate): asdict(FILTERS[rate]) for rate in RATES},
        "filter_algorithm": "Butterworth band-pass SOS, forward-backward, odd padding",
        "quality": asdict(QUALITY),
        "decision_reference": QUALITY_APPROVAL,
        "approved_severe_rules": list(APPROVED_SEVERE_RULES),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def _source_flags(data_dir: Path, source: SourceFile) -> dict[int, list[str]]:
    path = verify_source_file(data_dir, source)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        return {
            int(row["ecg_id"]): [
                column
                for column in (
                    "electrodes_problems",
                    "static_noise",
                    "burst_noise",
                    "baseline_drift",
                )
                if row[column].strip()
            ]
            for row in rows
        }


def _read_trace(data_dir: Path, entry: EcgEntry, rate: int) -> Signal:
    if rate not in RATES:
        raise ValueError("Expected a sample rate of 100 or 500 Hz")
    ecg_id = entry["ecg_id"]
    waveform = entry["waveforms"][str(rate)]
    suffix = "lr" if rate == 100 else "hr"
    stem = f"records{rate}/{ecg_id // 1000 * 1000:05d}/{ecg_id:05d}_{suffix}"
    if (
        waveform["sampling_rate_hz"] != rate
        or tuple(waveform["shape"]) != (len(LEAD_ORDER), 10 * rate)
        or waveform["header"]["path"] != f"{stem}.hea"
        or waveform["signal"]["path"] != f"{stem}.dat"
    ):
        raise ValueError(f"Invalid {rate} Hz pair for ECG {ecg_id}")
    header = verify_source_file(data_dir, waveform["header"])
    signal = resolve_source_file(data_dir, waveform["signal"]["path"])
    if header.with_suffix(".dat") != signal or header.suffix != ".hea":
        raise ValueError(f"Resolved WFDB paths do not form a pair for ECG {ecg_id}")
    trace = read_waveform(
        header.with_suffix(""), rate, signal_sha256=waveform["signal"]["sha256"]
    )
    validate_trace(trace, rate)
    return trace


def _exclusion_reasons(by_rate: dict[str, dict[str, list[str]]]) -> list[str]:
    return [
        rule
        for rule in APPROVED_SEVERE_RULES
        if any(rule in flags for flags in by_rate.values())
    ]


@dataclass
class _Measurements:
    samples: int
    total: Signal
    squared_total: Signal
    baseline_power: float
    high_frequency_power: float

    @classmethod
    def from_trace(
        cls, trace: Signal, baseline: Signal, high_frequency: Signal
    ) -> "_Measurements":
        return cls(
            trace.shape[-1],
            trace.sum(axis=-1),
            np.einsum("ij,ij->i", trace, trace),
            float(baseline.mean()),
            float(high_frequency.mean()),
        )


@dataclass
class _TraceMoments:
    count: int = 0
    samples: int = 0
    total: Signal = field(default_factory=lambda: np.zeros(len(LEAD_ORDER)))
    squared_total: Signal = field(default_factory=lambda: np.zeros(len(LEAD_ORDER)))
    baseline_power: float = 0.0
    high_frequency_power: float = 0.0

    def add(self, measured: _Measurements) -> None:
        self.count += 1
        self.samples += measured.samples
        self.total += measured.total
        self.squared_total += measured.squared_total
        self.baseline_power += measured.baseline_power
        self.high_frequency_power += measured.high_frequency_power

    def normalization(self) -> Normalization:
        mean = self.total / self.samples
        std = np.sqrt(np.maximum(self.squared_total / self.samples - mean**2, 0.0))
        return Normalization(
            tuple(mean), tuple(std), tuple(np.where(std > 0, std, 1.0))
        )

    def report(self, fit: Normalization) -> dict[str, object]:
        if self.count == 0:
            return {"recordings": 0}
        measured = self.normalization()
        return {
            "recordings": self.count,
            "physical_mv": {"mean": measured.mean_mv, "std": measured.std_mv},
            "train_normalized": {
                "mean": (
                    (np.asarray(measured.mean_mv) - fit.mean_mv) / fit.scale_mv
                ).tolist(),
                "std": (np.asarray(measured.std_mv) / fit.scale_mv).tolist(),
            },
            "baseline_rms_mv": (self.baseline_power / self.count) ** 0.5,
            "high_frequency_rms_mv": (self.high_frequency_power / self.count) ** 0.5,
        }


def _count_quality(
    splits: list[SplitRow], targets: list[TargetRow], quality: dict[str, QualityRow]
) -> dict[str, object]:
    report: dict[str, object] = {}
    for split in FOLDS:
        retained = [
            target
            for row, target in zip(splits, targets, strict=True)
            if row["split"] == split and target["exclusion_reason"] is None
        ]
        rows = [quality[str(target["ecg_id"])] for target in retained]
        excluded = [
            target
            for target, row_quality in zip(retained, rows, strict=True)
            if row_quality["screened_exclusion_reasons"]
        ]
        report[split] = {
            "candidate_recordings": len(retained),
            "screened_recordings": len(retained) - len(excluded),
            "excluded_recordings": len(excluded),
            "excluded_class_counts": class_counts(excluded),
            "excluded_by_reason": {
                reason: class_counts(
                    [
                        target
                        for target in excluded
                        if reason
                        in quality[str(target["ecg_id"])]["screened_exclusion_reasons"]
                    ]
                )
                for reason in APPROVED_SEVERE_RULES
            },
            "flagged_recordings_by_rate": {
                str(rate): dict(
                    Counter(flag for row in rows for flag in row["by_rate"][str(rate)])
                )
                for rate in RATES
            },
            "source_flagged_recordings": dict(
                Counter(flag for row in rows for flag in row["source_flags"])
            ),
        }
    return report


def _inputs(
    import_path: Path, target_dir: Path
) -> tuple[list[EcgEntry], list[SplitRow], list[TargetRow], str, str, SourceFile]:
    source, import_sha = load_import_manifest(import_path)
    splits, targets, targets_sha = load_targets(target_dir, import_sha256=import_sha)
    entries = sorted(source["records"], key=lambda row: row["ecg_id"])
    if any(
        entry["ecg_id"] != row["ecg_id"] or row["ecg_id"] != target["ecg_id"]
        for entry, row, target in zip(entries, splits, targets, strict=True)
    ):
        raise ValueError("Import, split, and target manifests disagree on ECG IDs")
    return entries, splits, targets, import_sha, targets_sha, source["metadata"]


def _measure_record(
    data_dir: Path, item: tuple[EcgEntry, bool]
) -> tuple[
    dict[str, dict[str, list[str]]], dict[int, tuple[_Measurements, _Measurements]]
]:
    entry, compare = item
    by_rate = {}
    measurements = {}
    for rate in RATES:
        try:
            raw = _read_trace(data_dir, entry, rate)
            baseline, high, ac = spectral_powers(raw, rate)
            by_rate[str(rate)] = quality_flags(raw, rate, high, ac)
            if compare:
                filtered = filter_trace(raw, rate)
                filtered_baseline, filtered_high, _ = spectral_powers(filtered, rate)
                measurements[rate] = (
                    _Measurements.from_trace(raw, baseline, high),
                    _Measurements.from_trace(
                        filtered, filtered_baseline, filtered_high
                    ),
                )
        except (OSError, ValueError) as error:
            raise ValueError(f"ECG {entry['ecg_id']}, {rate} Hz: {error}") from error
    return by_rate, measurements


def build_preprocessing(
    data_dir: Path,
    import_path: Path,
    target_dir: Path,
    output_dir: Path,
    *,
    workers: int = 1,
) -> str:
    """Scan the paired WFDB inputs and publish variant definitions and evidence."""
    if output_dir.resolve().is_relative_to(data_dir.resolve()):
        raise ValueError(
            "Preprocessing artifacts must be outside the raw dataset directory"
        )
    if set(APPROVED_SEVERE_RULES) - set(SEVERE_RULES) or (
        APPROVED_SEVERE_RULES and not QUALITY_APPROVAL
    ):
        raise ValueError("Severe rules require a supported rule and recorded approval")

    entries, splits, targets, import_sha, targets_sha, metadata = _inputs(
        import_path, target_dir
    )
    labels = _source_flags(data_dir, metadata)

    analysis_splits = ("train", "validation")
    # With no approved exclusions, the screened and filtered cohorts are identical.
    measured_variants = VARIANTS if APPROVED_SEVERE_RULES else VARIANTS[:2]
    moments = {
        (rate, variant, split): _TraceMoments()
        for rate in RATES
        for variant in measured_variants
        for split in analysis_splits
    }
    quality: dict[str, QualityRow] = {}
    progress = Progress("ptbxl.preprocessing", len(entries))
    inputs = (
        (entry, row["split"] in analysis_splits and target["exclusion_reason"] is None)
        for entry, row, target in zip(entries, splits, targets, strict=True)
    )
    measured_records = ordered_map(partial(_measure_record, data_dir), inputs, workers)
    for row, (by_rate, comparison) in zip(splits, measured_records, strict=True):
        ecg_id, split = row["ecg_id"], row["split"]
        reasons = _exclusion_reasons(by_rate)
        quality[str(ecg_id)] = {
            "by_rate": by_rate,
            "source_flags": labels[ecg_id],
            "screened_exclusion_reasons": reasons,
        }
        for rate, (raw, filtered) in comparison.items():
            moments[rate, "raw", split].add(raw)
            moments[rate, "filtered", split].add(filtered)
            if APPROVED_SEVERE_RULES and not reasons:
                moments[rate, "quality-screened", split].add(filtered)
        progress.update(len(quality))

    normalization: dict[str, dict[Variant, dict[str, object]]] = {}
    comparison_report: dict[str, dict[Variant, dict[str, dict[str, object]]]] = {}
    for rate in RATES:
        normalization[str(rate)] = {}
        comparison_report[str(rate)] = {}
        for variant in VARIANTS:
            measured: Variant = variant if variant in measured_variants else "filtered"
            training = moments[rate, measured, "train"]
            if not training.count:
                raise ValueError(
                    f"No training recordings for {rate} Hz {variant} normalization"
                )
            fit = training.normalization()
            normalization[str(rate)][variant] = asdict(fit)
            comparison_report[str(rate)][variant] = {
                split: moments[rate, measured, split].report(fit)
                for split in analysis_splits
            }
    files = {
        "quality.json": json_bytes(quality),
        "comparison.json": json_bytes(
            {
                "lead_order": LEAD_ORDER,
                "normalization_fit_split": "train",
                "normalization": normalization,
                "measurements": comparison_report,
                "quality_by_split": _count_quality(splits, targets, quality),
            }
        ),
    }
    manifest = json_bytes(
        {
            "schema_version": 1,
            "settings": _settings(),
            "lead_order": LEAD_ORDER,
            "input_units": "mV",
            "rates_hz": RATES,
            "import_sha256": import_sha,
            "target_manifest_sha256": targets_sha,
            "files": {
                name: sha256(contents).hexdigest() for name, contents in files.items()
            },
        }
    )
    publish_artifact(output_dir, {"manifest.json": manifest, **files})
    return sha256(manifest).hexdigest()


@dataclass
class PreprocessedDataset:
    """An indexed virtual dataset backed by the verified WFDB pairs."""

    data_dir: Path
    entries: dict[int, EcgEntry]
    splits: dict[int, Split]
    targets: dict[int, TargetRow]
    quality: dict[str, QualityRow]
    normalization: dict[str, dict[Variant, Normalization]]
    manifest_sha256: str

    def eligible_ids(self, split: Split, variant: Variant) -> list[int]:
        if split not in FOLDS or variant not in VARIANTS:
            raise ValueError("Unknown split or preprocessing variant")
        return [
            ecg_id
            for ecg_id, record_split in self.splits.items()
            if record_split == split and self._eligible(ecg_id, variant)
        ]

    def _eligible(self, ecg_id: int, variant: Variant) -> bool:
        return self.targets[ecg_id]["exclusion_reason"] is None and (
            variant != "quality-screened"
            or not self.quality[str(ecg_id)]["screened_exclusion_reasons"]
        )

    def waveform(
        self, ecg_id: int, rate: int, variant: Variant, *, normalized: bool = False
    ) -> Signal:
        """Read one cohort member in mV or with the stored training normalization."""
        if (
            variant not in VARIANTS
            or ecg_id not in self.entries
            or not self._eligible(ecg_id, variant)
        ):
            raise ValueError(f"ECG {ecg_id} is outside the requested cohort")
        trace = _read_trace(self.data_dir, self.entries[ecg_id], rate)
        if variant != "raw":
            trace = filter_trace(trace, rate)
        if normalized:
            trace = self.normalization[str(rate)][variant].apply(trace)
        return trace


def load_preprocessing(
    data_dir: Path, import_path: Path, target_dir: Path, directory: Path
) -> PreprocessedDataset:
    """Load the variants and verify inputs, settings, and generated file hashes."""
    entries, splits, targets, import_sha, targets_sha, _ = _inputs(
        import_path, target_dir
    )
    contents = (directory / "manifest.json").read_bytes()
    manifest = json.loads(contents)
    if (
        manifest["schema_version"] != 1
        or manifest["settings"] != _settings()
        or tuple(manifest["lead_order"]) != LEAD_ORDER
        or manifest["import_sha256"] != import_sha
        or manifest["target_manifest_sha256"] != targets_sha
    ):
        raise ValueError(
            "Stale preprocessing artifact; rebuild with the current inputs and settings"
        )
    files = {}
    for name in ("quality.json", "comparison.json"):
        payload = (directory / name).read_bytes()
        if sha256(payload).hexdigest() != manifest["files"][name]:
            raise ValueError(f"Preprocessing artifact checksum mismatch for {name}")
        files[name] = json.loads(payload)
    normalization = files["comparison.json"]["normalization"]
    return PreprocessedDataset(
        data_dir=data_dir,
        entries={entry["ecg_id"]: entry for entry in entries},
        splits={row["ecg_id"]: row["split"] for row in splits},
        targets={target["ecg_id"]: target for target in targets},
        quality=cast(dict[str, QualityRow], files["quality.json"]),
        normalization={
            str(rate): {
                variant: Normalization(**normalization[str(rate)][variant])
                for variant in VARIANTS
            }
            for rate in RATES
        },
        manifest_sha256=sha256(contents).hexdigest(),
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--import-manifest", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()
    configure_logging()
    try:
        with operation("ptbxl.preprocessing"):
            digest = build_preprocessing(
                args.data_dir,
                args.import_manifest,
                args.target_dir,
                args.output_dir,
                workers=args.workers,
            )
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({"preprocessing_manifest_sha256": digest}, sort_keys=True))
