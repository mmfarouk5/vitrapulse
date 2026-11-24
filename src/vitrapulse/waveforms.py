"""Decode a local WFDB pair and prepare the native PTB-XL low-rate record."""

from pathlib import Path

import wfdb

from vitrapulse.ptbxl import ECGRecord
from vitrapulse.signals import Lead, PreparedSignal, prepare_signal


def read_wfdb(record_path: str | Path) -> tuple[Lead, ...]:
    """Read the original channels of a single .hea/.dat pair in acquisition order."""
    base = Path(record_path)
    if base.suffix in {".hea", ".dat"}:
        base = base.with_suffix("")
    header = Path(f"{base}.hea")
    data = Path(f"{base}.dat")
    for member in (header, data):
        if not member.is_file():
            raise FileNotFoundError(f"Incomplete WFDB pair: missing {member.name}")

    # WFDB supplies default units/gains and its ASCII reader can discard µ.
    # Keep the declared units, and preserve ADC counts for uncalibrated leads.
    raw = header.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    lines = [
        line.split()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines or len(lines[0]) < 2 or "/" in lines[0][0]:
        raise ValueError("Expected a single-segment WFDB header")
    signals = lines[1:]
    if not signals or len(signals) != int(lines[0][1]):
        raise ValueError("WFDB channel count differs from signal lines")
    if any(len(fields) < 2 or fields[0] != data.name for fields in signals):
        raise ValueError("WFDB header must reference its paired .dat file")

    record = wfdb.rdrecord(
        str(base), physical=False, smooth_frames=False, ignore_skew=True
    )
    units = []
    for i, fields in enumerate(signals):
        calibration = fields[2] if len(fields) > 2 else ""
        gain_and_baseline, _, unit = calibration.partition("/")
        gain = gain_and_baseline.partition("(")[0]
        if not gain or float(gain) == 0:
            record.adc_gain[i], record.baseline[i] = 1, 0
            unit = "adu"
        units.append(unit)
    samples = record.dac(expanded=True)
    return tuple(
        Lead(
            name=record.sig_name[i] or f"channel {i + 1}",
            samples=channel,
            rate_hz=record.fs * record.samps_per_frame[i],
            unit=units[i],
            skew_samples=record.skew[i] or 0,
        )
        for i, channel in enumerate(samples)
    )


def prepare_ptbxl_record(dataset_root: str | Path, record: ECGRecord) -> PreparedSignal:
    """Read only filename_lr, then use the same preparation as an upload."""
    return prepare_signal(read_wfdb(Path(dataset_root) / record.filename_lr))
