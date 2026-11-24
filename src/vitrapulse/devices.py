"""Decode private ECG upload members and prepare the shared model input."""

import csv
import io
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError
from pydicom.uid import (
    ExplicitVRLittleEndian,
    GeneralECGWaveformStorage,
    ImplicitVRLittleEndian,
    TwelveLeadECGWaveformStorage,
)

from vitrapulse.signals import LEAD_ORDER, Lead, PreparedSignal, prepare_signal
from vitrapulse.waveforms import read_wfdb

# DICOM CID 3001, including the augmented limb leads (not derived leads).
_MDC_LEADS = dict(
    zip(
        (
            "2:1",
            "2:2",
            "2:61",
            "2:62",
            "2:63",
            "2:64",
            "2:3",
            "2:4",
            "2:5",
            "2:6",
            "2:7",
            "2:8",
        ),
        LEAD_ORDER,
        strict=True,
    )
)


def _read_csv(payload: bytes) -> tuple[Lead, ...]:
    try:
        stream = io.StringIO(payload.decode("utf-8-sig"), newline="")
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if len(header) < 2 or header[0] != "time_s":
            raise ValueError("missing_time_column")
        columns = []
        for column in header[1:]:
            match = re.fullmatch(r"(.+?)\s*\[([^\[\]]+)\]", column.strip())
            if match is None:
                raise ValueError("missing_column_unit")
            columns.append((match[1].strip(), match[2].strip()))
        data = np.asarray(
            [
                [float(value) if value.strip() else np.nan for value in row]
                for row in reader
            ],
            dtype=np.float64,
        )
    except (csv.Error, UnicodeError) as error:
        raise ValueError("invalid_csv") from error
    if data.ndim != 2 or len(data) < 2 or data.shape[1] != len(header):
        raise ValueError("invalid_csv_shape")
    times = data[:, 0]
    spacing = np.diff(times)
    if not np.isfinite(times).all() or times[0] != 0 or np.any(spacing <= 0):
        raise ValueError("invalid_time_axis")
    interval = times[-1] / (len(times) - 1)
    if not np.allclose(spacing, interval, atol=1e-8, rtol=1e-5):
        raise ValueError("irregular_sampling")
    rate = 1 / interval
    if not math.isfinite(rate):
        raise ValueError("invalid_time_axis")
    if abs(rate - round(rate)) < 1e-6:
        rate = round(rate)
    return tuple(
        Lead(name, data[:, index], rate, unit)
        for index, (name, unit) in enumerate(columns, 1)
    )


def _read_dicom(payload: bytes) -> tuple[Lead, ...]:
    dataset = pydicom.dcmread(io.BytesIO(payload))
    if dataset.SOPClassUID not in (
        TwelveLeadECGWaveformStorage,
        GeneralECGWaveformStorage,
    ):
        raise ValueError("unsupported_dicom_sop_class")
    if dataset.file_meta.TransferSyntaxUID not in (
        ExplicitVRLittleEndian,
        ImplicitVRLittleEndian,
    ):
        raise ValueError("unsupported_dicom_transfer_syntax")
    if len(dataset.WaveformSequence) != 1:
        raise ValueError("unsupported_multiplex_groups")
    group = dataset.WaveformSequence[0]
    if group.WaveformSampleInterpretation != "SS" or group.WaveformBitsAllocated != 16:
        raise ValueError("unsupported_sample_encoding")
    sample_count = int(group.NumberOfWaveformSamples)
    channel_count = int(group.NumberOfWaveformChannels)
    channels = group.ChannelDefinitionSequence
    if channel_count != len(channels) or channel_count < 1 or sample_count < 1:
        raise ValueError("invalid_channel_dimensions")
    data = np.frombuffer(group.WaveformData, dtype="<i2")
    if data.size != sample_count * channel_count:
        raise ValueError("invalid_waveform_length")
    data = data.reshape(sample_count, channel_count)
    rate = float(group.SamplingFrequency)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("invalid_sampling_rate")
    padding = None
    if "WaveformPaddingValue" in group:
        padding = int.from_bytes(group.WaveformPaddingValue, "little", signed=True)
    original = []
    for i, channel in enumerate(channels):
        source = channel.ChannelSourceSequence
        if len(source) != 1:
            raise ValueError("ambiguous_channel_source")
        code = str(source[0].CodeValue)
        scheme = str(source[0].CodingSchemeDesignator)
        name = _MDC_LEADS.get(code) if scheme == "MDC" else None
        name = name or f"{scheme} {code}"
        samples = data[:, i].astype(np.float64)
        if padding is not None:
            samples[data[:, i] == padding] = np.nan
        unit = "adu"
        if "ChannelSensitivity" in channel:
            units = channel.ChannelSensitivityUnitsSequence
            if len(units) != 1:
                raise ValueError("ambiguous_channel_unit")
            unit = str(units[0].CodeValue)
            if units[0].CodingSchemeDesignator != "UCUM":
                unit = f"{units[0].CodingSchemeDesignator} {unit}"
            gain = float(channel.ChannelSensitivity) * float(
                channel.ChannelSensitivityCorrectionFactor
            )
            baseline = float(channel.ChannelBaseline)
            if not math.isfinite(gain) or not gain or not math.isfinite(baseline):
                raise ValueError("invalid_channel_calibration")
            samples = samples * gain + baseline
        sample_skew = channel.get("ChannelSampleSkew")
        time_skew = channel.get("ChannelTimeSkew")
        if (
            sample_skew is not None
            and time_skew is not None
            and not math.isclose(
                float(sample_skew), float(time_skew) * rate, abs_tol=1e-8
            )
        ):
            raise ValueError("ambiguous_channel_skew")
        skew = (
            float(sample_skew)
            if sample_skew is not None
            else float(time_skew or 0) * rate
        )
        skew += float(channel.get("ChannelOffset", 0)) * rate
        if not math.isfinite(skew):
            raise ValueError("invalid_channel_skew")
        original.append(Lead(name, samples, rate, unit, skew))
    return tuple(original)


def read_upload(files: dict[str, bytes], format: str) -> tuple[Lead, ...]:
    """Read the supplied file(s) without modifying their bytes or exposing names in errors."""
    if not files or any(
        not name or name in (".", "..") or "/" in name or "\\" in name or "\0" in name
        for name in files
    ):
        raise ValueError("invalid_file_name")
    names = [Path(name) for name in files]
    if format == "wfdb":
        if (
            len(names) != 2
            or {path.suffix for path in names} != {".hea", ".dat"}
            or names[0].stem != names[1].stem
        ):
            raise ValueError("incomplete_wfdb_pair")
        with TemporaryDirectory() as tmp:
            for name, payload in files.items():
                (Path(tmp) / name).write_bytes(payload)
            try:
                return read_wfdb(Path(tmp) / names[0].stem)
            except (
                ValueError,
                EOFError,
                KeyError,
                IndexError,
                NotImplementedError,
                OSError,
            ) as error:
                raise ValueError("invalid_wfdb_record") from error
    if format == "csv" and len(names) == 1 and names[0].suffix.lower() == ".csv":
        return _read_csv(files[names[0].name])
    if (
        format == "dicom"
        and len(names) == 1
        and names[0].suffix.lower() in (".dcm", ".dicom")
    ):
        try:
            return _read_dicom(files[names[0].name])
        except (
            InvalidDicomError,
            AttributeError,
            KeyError,
            TypeError,
            EOFError,
            IndexError,
        ) as error:
            raise ValueError("invalid_dicom_waveform") from error
    raise ValueError("unsupported_upload_format")


def prepare_upload(original: tuple[Lead, ...]) -> PreparedSignal:
    return prepare_signal(original, allow_500hz=True)
