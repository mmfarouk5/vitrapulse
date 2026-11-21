"""Shared preprocessing for lead-by-sample ECGs in millivolts."""

from dataclasses import dataclass
from functools import cache
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, sosfiltfilt  # type: ignore[import-untyped]

from vitrapulse.data.ptbxl import LEAD_ORDER

type Signal = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FilterSettings:
    # The lower cutoff suppresses baseline wander in the candidate band-pass.
    highpass_hz: float
    lowpass_hz: float
    order: int = 2
    pad_seconds: float = 1.0


FILTERS: Final = {
    100: FilterSettings(highpass_hz=0.5, lowpass_hz=40.0),
    500: FilterSettings(highpass_hz=0.5, lowpass_hz=100.0),
}


@dataclass(frozen=True, slots=True)
class QualitySettings:
    flat_range_mv: float = 0.005
    lead_off_seconds: float = 0.5
    clipping_seconds: float = 0.04
    clipping_min_amplitude_mv: float = 2.5
    noise_lower_hz: float = 25.0
    noise_min_rms_mv: float = 0.025
    noise_min_power_fraction: float = 0.35


QUALITY: Final = QualitySettings()


@dataclass(frozen=True, slots=True)
class Normalization:
    mean_mv: tuple[float, ...]
    std_mv: tuple[float, ...]
    scale_mv: tuple[float, ...]

    def apply(self, trace: Signal) -> Signal:
        centered = trace - np.asarray(self.mean_mv)[:, None]
        normalized: Signal = centered / np.asarray(self.scale_mv)[:, None]
        return normalized


def validate_trace(trace: Signal, rate: int) -> None:
    if rate not in FILTERS or trace.shape != (len(LEAD_ORDER), 10 * rate):
        raise ValueError("Expected a 10-second, 12-lead trace at 100 or 500 Hz")
    if not np.isfinite(trace).all():
        raise ValueError("Waveform contains non-finite samples")


@cache
def _filter_coefficients(rate: int) -> Signal:
    settings = FILTERS[rate]
    coefficients: Signal = butter(
        settings.order,
        (settings.highpass_hz, settings.lowpass_hz),
        btype="bandpass",
        fs=rate,
        output="sos",
    )
    return coefficients


def filter_trace(trace: Signal, rate: int) -> Signal:
    """Apply the candidate zero-phase band-pass without changing the input."""
    validate_trace(trace, rate)
    result: Signal = sosfiltfilt(
        _filter_coefficients(rate),
        trace,
        axis=-1,
        padtype="odd",
        padlen=int(FILTERS[rate].pad_seconds * rate),
    )
    return result


@cache
def _frequency_masks(
    count: int, rate: int
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    frequencies = np.fft.rfftfreq(count, d=1 / rate)
    baseline = (frequencies > 0) & (frequencies <= FILTERS[rate].highpass_hz)
    high_frequency = frequencies >= QUALITY.noise_lower_hz
    return baseline, high_frequency


def spectral_powers(trace: Signal, rate: int) -> tuple[Signal, Signal, Signal]:
    """Per-lead mean-square power for baseline wander, high frequencies and AC."""
    count = trace.shape[-1]
    power = (np.abs(np.fft.rfft(trace, axis=-1)) / count) ** 2
    power[:, 1:-1] *= 2  # The omitted negative frequencies carry the same power.
    baseline, high_frequency = _frequency_masks(count, rate)
    return (
        power[:, baseline].sum(axis=-1),
        power[:, high_frequency].sum(axis=-1),
        power[:, 1:].sum(axis=-1),
    )


def _sustained(mask: NDArray[np.bool_], samples: int) -> NDArray[np.bool_]:
    # A window with all samples marked reaches the requested run length.
    counts = np.cumsum(np.pad(mask, ((0, 0), (1, 0))), axis=-1, dtype=np.int32)
    return np.any(counts[:, samples:] - counts[:, :-samples] == samples, axis=-1)


def quality_flags(
    trace: Signal, rate: int, high_frequency_power: Signal, ac_power: Signal
) -> dict[str, list[str]]:
    """Return candidate quality flags with the leads that triggered them."""
    peak = trace.max(axis=-1, keepdims=True)
    trough = trace.min(axis=-1, keepdims=True)
    flat = (peak - trough)[:, 0] <= QUALITY.flat_range_mv
    lead_off = _sustained(trace == 0, round(QUALITY.lead_off_seconds * rate))
    clipping = _sustained(
        (trace == peak) & (peak >= QUALITY.clipping_min_amplitude_mv),
        round(QUALITY.clipping_seconds * rate),
    ) | _sustained(
        (trace == trough) & (trough <= -QUALITY.clipping_min_amplitude_mv),
        round(QUALITY.clipping_seconds * rate),
    )
    noise = (high_frequency_power >= QUALITY.noise_min_rms_mv**2) & (
        high_frequency_power >= QUALITY.noise_min_power_fraction * ac_power
    )
    conditions = {
        "lead_off": lead_off,
        "clipping": clipping & ~flat,
        "flat_signal": flat,
        "noise": noise,
    }
    flags = {
        flag: [lead for lead, found in zip(LEAD_ORDER, matches, strict=True) if found]
        for flag, matches in conditions.items()
        if matches.any()
    }
    if flat.all():
        flags["all_leads_flat"] = list(LEAD_ORDER)
    return flags
