"""Prepare the native 100 Hz baseline input while retaining the source leads."""

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly

LEAD_ORDER = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
_NAMES = {name.upper(): name for name in LEAD_ORDER} | {
    "DI": "I",
    "DII": "II",
    "DIII": "III",
}
_MV_FACTOR = {"V": 1000.0, "mV": 1.0, "uV": 0.001}


@dataclass(frozen=True)
class Lead:
    """One original channel in acquisition order, with its native time and scale."""

    name: str
    samples: NDArray[np.float64]
    rate_hz: float
    unit: str
    skew_samples: float = 0


@dataclass(frozen=True)
class QualityFlag:
    reason: str
    leads: tuple[str, ...]
    blocks_scoring: bool


@dataclass(frozen=True)
class PreparedSignal:
    original: tuple[Lead, ...]
    model_input_mv: NDArray[np.float32] | None
    flags: tuple[QualityFlag, ...]

    @property
    def decision(self) -> Literal["score", "manual_review"]:
        return "manual_review" if self.model_input_mv is None else "score"


def canonical_name(name: str) -> str | None:
    name = re.sub(r"^(?:ECG|LEAD)(?:\s+|[:_]\s*)", "", name.strip().upper())
    name = re.sub(r"^V[ -]+([1-6])$", r"V\1", name)
    return _NAMES.get(name)


def _sample_quality(samples: NDArray[np.float64]) -> str | None:
    if not samples.size or not np.isfinite(samples).all():
        return "missing_samples"
    low, high = samples.min(), samples.max()
    if low == high:
        return "constant_lead"
    # Five consecutive samples at one extreme of a nonconstant trace.
    for limit in (low, high):
        positions = np.flatnonzero(samples == limit)
        if np.any(positions[4:] - positions[:-4] == 4):
            return "possible_clipping"
    return None


def prepare_signal(
    original: tuple[Lead, ...], *, allow_500hz: bool = False
) -> PreparedSignal:
    """Return a separate [lead, time] mV array or reasons for manual review."""
    issues: dict[str, list[str]] = defaultdict(list)
    seen = set()
    channels = {}
    high_rate = (
        allow_500hz and bool(original) and all(lead.rate_hz == 500 for lead in original)
    )
    source_rate = 500 if high_rate else 100
    for lead in original:
        name = canonical_name(lead.name)
        if name is None:
            issues["unexpected_lead"].append(lead.name)
            continue
        if name in seen:
            issues["duplicate_lead"].append(name)
        seen.add(name)
        if lead.rate_hz != source_rate:
            issues["unsupported_rate"].append(name)
        if lead.skew_samples:
            issues["channel_skew"].append(name)
        samples = lead.samples
        if samples.ndim != 1:
            raise ValueError("Each source lead must be a one-dimensional array")
        if samples.size != 10 * lead.rate_hz:
            issues["unsupported_duration"].append(name)
        unit = lead.unit.strip().replace("µ", "u").replace("μ", "u")
        factor = _MV_FACTOR.get(unit)
        if unit == "adu":
            issues["uncalibrated_lead"].append(name)
        elif factor is None:
            issues["unknown_unit"].append(name)
        quality = _sample_quality(samples)
        if quality:
            issues[quality].append(name)
            if quality != "possible_clipping":
                continue
        if (
            factor is not None
            and samples.size == 10 * source_rate
            and lead.rate_hz == source_rate
        ):
            with np.errstate(over="ignore"):
                mv = (samples * factor).astype(np.float32)
            if np.isfinite(mv).all():
                channels[name] = mv
            else:
                issues["nonfinite_mv"].append(name)

    missing = [name for name in LEAD_ORDER if name not in seen]
    if missing:
        issues["missing_lead"] = missing
    flags = tuple(
        QualityFlag(reason, tuple(dict.fromkeys(names)), reason != "possible_clipping")
        for reason, names in issues.items()
    )
    model_input = None
    if not any(flag.blocks_scoring for flag in flags):
        model_input = np.stack([channels[name] for name in LEAD_ORDER])
        if high_rate:
            # A centered low-pass FIR aligns output sample j with source sample 5*j.
            model_input = resample_poly(
                model_input.astype(np.float64), 1, 5, axis=1, padtype="line"
            ).astype(np.float32)
            if not np.isfinite(model_input).all():
                affected = tuple(
                    name
                    for name, values in zip(LEAD_ORDER, model_input, strict=True)
                    if not np.isfinite(values).all()
                )
                flags += (QualityFlag("nonfinite_mv", affected, True),)
                model_input = None
    return PreparedSignal(original, model_input, flags)
