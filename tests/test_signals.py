import numpy as np
import pytest

from vitrapulse.data.constants import EXPECTED_LEADS
from vitrapulse.data.errors import SignalQualityError
from vitrapulse.data.signals import (
    SignalQualityConfig,
    preprocess_signal,
    validate_signal,
)


def valid_signal() -> np.ndarray:
    time = np.linspace(0.0, 10.0, 1000, endpoint=False)
    return np.stack(
        [0.1 * np.sin(2 * np.pi * (index + 1) * time) for index in range(12)],
        axis=1,
    )


def test_valid_signal_passes_and_preprocessing_is_repeatable() -> None:
    signal = valid_signal()
    config = SignalQualityConfig()

    quality = validate_signal(
        signal,
        sampling_rate=100,
        lead_names=EXPECTED_LEADS,
        config=config,
    )
    first = preprocess_signal(signal)
    second = preprocess_signal(signal)

    assert quality.passed is True
    assert quality.issues == ()
    assert first.dtype == np.float32
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(np.median(first, axis=0), 0.0, atol=1e-7)


def test_signal_quality_reports_flatline_and_shape_errors() -> None:
    signal = valid_signal()
    signal[:, 0] = 0.0

    quality = validate_signal(
        signal[:-1],
        sampling_rate=100,
        lead_names=EXPECTED_LEADS,
        config=SignalQualityConfig(),
    )

    assert quality.passed is False
    assert "unexpected_signal_shape" in quality.issues
    assert "flatline_lead" in quality.issues


def test_signal_quality_reports_non_finite_and_wrong_leads() -> None:
    signal = valid_signal()
    signal[0, 0] = np.nan

    quality = validate_signal(
        signal,
        sampling_rate=100,
        lead_names=tuple(reversed(EXPECTED_LEADS)),
        config=SignalQualityConfig(),
    )

    assert quality.passed is False
    assert "non_finite_values" in quality.issues
    assert "unexpected_lead_order" in quality.issues


def test_preprocessing_rejects_non_finite_signal() -> None:
    signal = valid_signal()
    signal[0, 0] = np.inf

    with pytest.raises(SignalQualityError, match="non-finite"):
        preprocess_signal(signal)
