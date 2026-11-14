"""WFDB signal loading, deterministic preprocessing, and quality checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import wfdb

from vitrapulse.data.constants import EXPECTED_LEADS
from vitrapulse.data.errors import SignalQualityError
from vitrapulse.data.records import PtbxlRecord

FloatArray = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class SignalQualityConfig:
    """Transparent thresholds applied before model preprocessing."""

    sampling_rate: int = 100
    duration_seconds: int = 10
    lead_count: int = 12
    minimum_lead_range_mv: float = 1e-6
    maximum_absolute_amplitude_mv: float = 20.0


@dataclass(frozen=True, slots=True)
class SignalQualityResult:
    """Machine-readable waveform quality outcome."""

    passed: bool
    issues: tuple[str, ...]


def validate_signal(
    signal: npt.ArrayLike,
    *,
    sampling_rate: int,
    lead_names: tuple[str, ...] | list[str],
    config: SignalQualityConfig,
) -> SignalQualityResult:
    """Validate dimensions, leads, finite values, range, and amplitude."""
    array = np.asarray(signal)
    issues: list[str] = []
    expected_samples = config.sampling_rate * config.duration_seconds
    if array.ndim != 2:
        return SignalQualityResult(False, ("signal_not_2d",))
    if sampling_rate != config.sampling_rate:
        issues.append("unexpected_sampling_rate")
    if array.shape != (expected_samples, config.lead_count):
        issues.append("unexpected_signal_shape")
    normalized_leads = tuple(name.upper() for name in lead_names)
    if normalized_leads != EXPECTED_LEADS:
        issues.append("unexpected_lead_order")
    if not np.isfinite(array).all():
        issues.append("non_finite_values")
    else:
        lead_ranges = np.ptp(array, axis=0)
        if np.any(lead_ranges <= config.minimum_lead_range_mv):
            issues.append("flatline_lead")
        if np.max(np.abs(array), initial=0.0) > config.maximum_absolute_amplitude_mv:
            issues.append("amplitude_out_of_range")
    return SignalQualityResult(not issues, tuple(issues))


def preprocess_signal(signal: npt.ArrayLike) -> FloatArray:
    """Median-center each lead while preserving physical amplitude scale."""
    array = np.asarray(signal, dtype=np.float32)
    if array.ndim != 2:
        raise SignalQualityError("Signal must be a two-dimensional array")
    if not np.isfinite(array).all():
        raise SignalQualityError("Signal contains non-finite values")
    centered = array - np.median(array, axis=0, keepdims=True)
    return np.asarray(centered, dtype=np.float32)


def _safe_record_path(data_dir: Path, relative_record: str) -> Path:
    root = data_dir.resolve()
    candidate = (root / relative_record).resolve()
    if not candidate.is_relative_to(root):
        raise SignalQualityError("WFDB record path escapes the dataset directory")
    return candidate


def load_signal(
    record: PtbxlRecord,
    *,
    data_dir: Path,
    sampling_rate: int = 100,
    preprocess: bool = True,
    require_quality: bool = True,
) -> tuple[FloatArray, SignalQualityResult]:
    """Load one pinned PTB-XL waveform and apply the quality contract."""
    if sampling_rate not in {100, 500}:
        raise SignalQualityError("PTB-XL sampling rate must be 100 or 500 Hz")
    relative_path = record.filename_lr if sampling_rate == 100 else record.filename_hr
    record_path = _safe_record_path(data_dir, relative_path)
    signal, metadata = wfdb.rdsamp(str(record_path))
    observed_rate = int(metadata.get("fs", 0))
    lead_names = tuple(str(name) for name in metadata.get("sig_name", ()))
    quality = validate_signal(
        signal,
        sampling_rate=observed_rate,
        lead_names=lead_names,
        config=SignalQualityConfig(sampling_rate=sampling_rate),
    )
    if require_quality and not quality.passed:
        raise SignalQualityError(
            f"ECG {record.ecg_id} failed signal checks: {quality.issues}"
        )
    output = preprocess_signal(signal) if preprocess else np.asarray(signal, np.float32)
    return output, quality


def metadata_quality_flags(record: PtbxlRecord) -> tuple[str, ...]:
    """Return non-empty PTB-XL technician-provided quality annotations."""
    return tuple(
        field
        for field, value in sorted(record.quality_metadata.items())
        if value and value.lower() not in {"false", "0", "0.0", "nan"}
    )
