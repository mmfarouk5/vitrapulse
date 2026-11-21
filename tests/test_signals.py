import numpy as np
import pytest

from vitrapulse.data.signals import filter_trace, quality_flags, spectral_powers


@pytest.mark.parametrize("rate", [100, 500])
def test_band_pass_reduces_wander_and_out_of_band_noise(rate: int) -> None:
    time = np.arange(10 * rate) / rate
    out_of_band_hz = 45 if rate == 100 else 120
    raw = np.tile(
        1.5
        + np.sin(2 * np.pi * 8 * time)
        + 1.2 * np.sin(2 * np.pi * 0.2 * time)
        + 0.8 * np.sin(2 * np.pi * out_of_band_hz * time),
        (12, 1),
    )
    original = raw.copy()
    filtered = filter_trace(raw, rate)
    raw_baseline, raw_high, raw_ac = spectral_powers(raw, rate)
    filtered_baseline, filtered_high, _ = spectral_powers(filtered, rate)

    np.testing.assert_array_equal(raw, original)
    assert filtered.shape == (12, 10 * rate)
    assert np.all(filtered_baseline < raw_baseline / 30)
    assert np.all(filtered_high < raw_high / 4)
    assert quality_flags(raw, rate, raw_high, raw_ac) == {}
    interior = slice(rate, -rate)
    np.testing.assert_allclose(
        filtered[0, interior] @ np.sin(2 * np.pi * 8 * time[interior]) / (4 * rate),
        1,
        atol=0.02,
    )


@pytest.mark.parametrize("rate", [100, 500])
def test_quality_flags_identify_the_affected_leads(rate: int) -> None:
    time = np.arange(10 * rate) / rate
    trace = np.tile(np.sin(2 * np.pi * 4 * time), (12, 1))
    trace[0, :rate] = 0
    trace[1, :rate] = 3.0
    trace[2] = 0.15
    trace[3] = np.sin(2 * np.pi * 35 * time)
    _, high, ac = spectral_powers(trace, rate)
    assert quality_flags(trace, rate, high, ac) == {
        "lead_off": ["I"],
        "clipping": ["II"],
        "flat_signal": ["III"],
        "noise": ["AVR"],
    }

    trace.fill(0.0)
    _, high, ac = spectral_powers(trace, rate)
    assert len(quality_flags(trace, rate, high, ac)["all_leads_flat"]) == 12


def test_invalid_trace_fails_before_filtering() -> None:
    trace = np.zeros((12, 1000))
    with pytest.raises(ValueError, match="10-second"):
        filter_trace(trace, 500)
    trace[0, 200] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        filter_trace(trace, 100)
