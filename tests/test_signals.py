from pathlib import Path

import numpy as np
import pytest

from vitrapulse.ptbxl import read_metadata
from vitrapulse.signals import LEAD_ORDER, prepare_signal
from vitrapulse.waveforms import prepare_ptbxl_record, read_wfdb


def write_pair(
    base: Path,
    names: tuple[str, ...] = LEAD_ORDER,
    units: tuple[str, ...] = ("mV",) * 12,
    rate: int = 100,
    length: int = 1000,
) -> np.ndarray:
    """Encode multiplexed format 16 with a nonzero baseline and known gain."""
    base.parent.mkdir(parents=True, exist_ok=True)
    counts = ((np.arange(length)[:, None] % 101) + np.arange(len(names)) * 10).astype(
        "<i2"
    )
    counts.tofile(base.with_suffix(".dat"))
    header = [f"{base.name} {len(names)} {rate} {length}"]
    for index, (name, unit) in enumerate(zip(names, units, strict=True)):
        channel = counts[:, index]
        header.append(
            f"{base.name}.dat 16 10(30)/{unit} 16 0 {channel[0]} "
            f"{channel.sum() % 65536} 0 {name}"
        )
    base.with_suffix(".hea").write_text("\n".join(header) + "\n")
    return counts


def test_training_and_upload_prepare_the_same_physical_signal(tmp_path: Path) -> None:
    base = tmp_path / "records100/00000/00001_lr"
    names = (
        "v 6",
        "aVf",
        "lead II",
        "V4",
        "DIII",
        "avr",
        "ECG I",
        "V-1",
        "AVL",
        "V5",
        "v3",
        "V2",
    )
    units = ("uV", "V", "mV", "µV", "μV", "mV", "mV", "mV", "mV", "mV", "mV", "mV")
    raw = write_pair(base, names, units)
    canonical_indices = [6, 2, 4, 5, 8, 1, 7, 11, 10, 3, 9, 0]
    factors = [0.001, 1000, 1, 0.001, 0.001, 1, 1, 1, 1, 1, 1, 1]
    (tmp_path / "ptbxl_database.csv").write_text(
        "ecg_id,patient_id,strat_fold,filename_lr,filename_hr,scp_codes\n"
        "1,10,1,records100/00000/00001_lr,records500/00000/00001_hr,{}\n"
    )
    (tmp_path / "scp_statements.csv").write_text(
        ",diagnostic,diagnostic_class,diagnostic_subclass\nNORM,1,NORM,NORM\n"
    )
    record = read_metadata(tmp_path).records[1]
    training = prepare_ptbxl_record(tmp_path, record)
    original = read_wfdb(base.with_suffix(".hea"))
    upload = prepare_signal(original)
    assert upload.original is original
    assert tuple(lead.name for lead in original) == names
    assert tuple(lead.unit for lead in original) == units
    assert all(lead.rate_hz == 100 for lead in original)
    expected_native = (raw.astype(float) - 30) / 10
    np.testing.assert_array_equal(
        np.column_stack([lead.samples for lead in original]), expected_native
    )
    expected_mv = (expected_native * factors).T[canonical_indices].astype(np.float32)
    assert upload.decision == training.decision == "score"
    assert upload.flags == ()
    assert expected_mv.shape == (12, 1000)
    assert np.isfinite(upload.model_input_mv).all()
    np.testing.assert_array_equal(upload.model_input_mv, expected_mv)
    np.testing.assert_array_equal(training.model_input_mv, expected_mv)
    assert not np.shares_memory(upload.model_input_mv, original[0].samples)


@pytest.mark.parametrize("absent", [".hea", ".dat"])
def test_incomplete_pair(tmp_path: Path, absent: str) -> None:
    base = tmp_path / "fixture"
    write_pair(base)
    base.with_suffix(absent).unlink()
    with pytest.raises(FileNotFoundError, match=f"missing fixture\\{absent}"):
        read_wfdb(base)


def test_header_must_reference_its_pair(tmp_path: Path) -> None:
    base = tmp_path / "fixture"
    write_pair(base)
    header = base.with_suffix(".hea")
    header.write_text(header.read_text().replace("fixture.dat", "other.dat"))
    with pytest.raises(ValueError, match="paired .dat"):
        read_wfdb(base)


@pytest.mark.parametrize(
    ("rate", "length", "reason"),
    [
        (100, 999, "unsupported_duration"),
        (100, 1001, "unsupported_duration"),
        (500, 5000, "unsupported_rate"),
    ],
)
def test_unsupported_timing_preserves_full_trace(
    tmp_path: Path, rate: int, length: int, reason: str
) -> None:
    base = tmp_path / "fixture"
    write_pair(base, rate=rate, length=length)
    result = prepare_signal(read_wfdb(base))
    assert result.decision == "manual_review" and result.model_input_mv is None
    assert len(result.flags) == 1
    assert result.flags[0].reason == reason and result.flags[0].leads == LEAD_ORDER
    assert all(
        lead.samples.size == length and lead.rate_hz == rate for lead in result.original
    )


def test_missing_duplicate_and_unknown_units(tmp_path: Path) -> None:
    base = tmp_path / "fixture"
    names = ("I", "Lead I", "ECG -aVR", *LEAD_ORDER[3:])
    write_pair(base, names, ("mmHg", *("mV",) * 11))
    result = prepare_signal(read_wfdb(base))
    assert result.decision == "manual_review"
    assert result.model_input_mv is None
    assert {flag.reason: flag.leads for flag in result.flags} == {
        "missing_lead": ("II", "III"),
        "duplicate_lead": ("I",),
        "unexpected_lead": ("ECG -aVR",),
        "unknown_unit": ("I",),
    }


@pytest.mark.parametrize(
    ("old", "new", "unit"),
    [
        ("10(30)/mV", "10(30)", ""),
        ("10(30)/mV", "0(30)/mV", "adu"),
    ],
)
def test_implicit_scaling_cannot_enable_scoring(
    tmp_path: Path, old: str, new: str, unit: str
) -> None:
    base = tmp_path / "fixture"
    raw = write_pair(base)
    header = base.with_suffix(".hea")
    header.write_text(header.read_text().replace(old, new, 1))
    result = prepare_signal(read_wfdb(base))
    assert result.decision == "manual_review"
    expected_reason = "uncalibrated_lead" if unit == "adu" else "unknown_unit"
    assert result.flags[0].reason == expected_reason and result.flags[0].leads == ("I",)
    assert result.original[0].unit == unit
    if unit == "adu":
        np.testing.assert_array_equal(result.original[0].samples, raw[:, 0])


def test_missing_samples_and_constant_leads(tmp_path: Path) -> None:
    base = tmp_path / "fixture"
    raw = write_pair(base)
    raw[7, 1] = -32768  # WFDB format 16 missing-sample code
    raw[:, 4] = -1
    raw.tofile(base.with_suffix(".dat"))
    result = prepare_signal(read_wfdb(base))
    assert result.decision == "manual_review" and result.model_input_mv is None
    assert {flag.reason: flag.leads for flag in result.flags} == {
        "missing_samples": ("II",),
        "constant_lead": ("aVL",),
    }
    assert np.isnan(result.original[1].samples[7])


def test_quality_note_alone_keeps_ecg_eligible(tmp_path: Path) -> None:
    base = tmp_path / "fixture"
    raw = write_pair(base)
    raw[20:25, 2] = 500
    raw[80:85, 5] = -100
    raw.tofile(base.with_suffix(".dat"))
    result = prepare_signal(read_wfdb(base))
    assert result.decision == "score"
    assert len(result.flags) == 1
    note = result.flags[0]
    assert (note.reason, note.leads, note.blocks_scoring) == (
        "possible_clipping",
        ("III", "aVF"),
        False,
    )
    assert np.all(result.model_input_mv[2, 20:25] == 47)


def test_channel_skew_is_preserved_for_review(tmp_path: Path) -> None:
    base = tmp_path / "fixture"
    write_pair(base)
    header = base.with_suffix(".hea")
    original = read_wfdb(base)
    header.write_text(header.read_text().replace(" 16 10(", " 16:2 10(", 1))
    result = prepare_signal(read_wfdb(base))
    assert result.decision == "manual_review"
    assert result.flags[0].reason == "channel_skew" and result.flags[0].leads == ("I",)
    assert result.original[0].skew_samples == 2
    np.testing.assert_array_equal(result.original[0].samples, original[0].samples)
