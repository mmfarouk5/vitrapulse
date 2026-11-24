from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import wfdb
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    TwelveLeadECGWaveformStorage,
    generate_uid,
)

from vitrapulse.devices import prepare_upload, read_upload
from vitrapulse.signals import LEAD_ORDER, Lead


def coded(value, scheme):
    item = Dataset()
    item.CodeValue, item.CodingSchemeDesignator, item.CodeMeaning = value, scheme, value
    return [item]


def dicom_bytes(samples, codes, rate=100, *, unit="uV", skew=0):
    ds = Dataset()
    ds.SOPInstanceUID, ds.SOPClassUID = generate_uid(), TwelveLeadECGWaveformStorage
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    group = Dataset()
    group.NumberOfWaveformSamples, group.NumberOfWaveformChannels = samples.shape
    group.SamplingFrequency = rate
    group.WaveformBitsAllocated, group.WaveformSampleInterpretation = 16, "SS"
    group.WaveformData = samples.astype("<i2").tobytes()
    group.WaveformPaddingValue = (-32768).to_bytes(2, "little", signed=True)
    group.ChannelDefinitionSequence = []
    for code in codes:
        channel = Dataset()
        channel.ChannelSourceSequence = coded(code, "MDC")
        channel.ChannelSensitivityUnitsSequence = coded(unit, "UCUM")
        channel.ChannelSensitivity = 2
        channel.ChannelSensitivityCorrectionFactor = 0.25
        channel.ChannelBaseline = 11
        channel.ChannelSampleSkew = skew
        group.ChannelDefinitionSequence.append(channel)
    ds.WaveformSequence = [group]
    stream = BytesIO()
    ds.save_as(stream, enforce_file_format=True)
    return stream.getvalue()


@pytest.mark.parametrize("rate", [100, 500])
def test_same_physical_trace_in_three_encodings(tmp_path: Path, rate: int) -> None:
    names = LEAD_ORDER[::-1]
    codes = [
        "2:8",
        "2:7",
        "2:6",
        "2:5",
        "2:4",
        "2:3",
        "2:64",
        "2:63",
        "2:62",
        "2:61",
        "2:2",
        "2:1",
    ]
    times = np.arange(10 * rate) / rate
    raw = np.round(1100 * np.sin(times[:, None] * 4 + np.arange(12))).astype("int64")
    mv = (raw * 0.5 + 11) / 1000
    wfdb.wrsamp(
        "fixture",
        fs=rate,
        units=["mV"] * 12,
        sig_name=list(names),
        fmt=["16"] * 12,
        d_signal=raw,
        adc_gain=[2000] * 12,
        baseline=[-22] * 12,
        write_dir=str(tmp_path),
    )
    pair = {file.name: file.read_bytes() for file in tmp_path.iterdir()}
    csv = BytesIO()
    np.savetxt(
        csv,
        np.column_stack((times, mv)),
        delimiter=",",
        fmt="%.8f",
        comments="",
        header="time_s," + ",".join(name + " [mV]" for name in names),
    )
    did = dicom_bytes(raw, codes, rate)
    results = []
    for fmt, files, scale in [
        ("wfdb", pair, 1),
        ("csv", {"trace.csv": csv.getvalue()}, 1),
        ("dicom", {"trace.dcm": did}, 0.001),
    ]:
        native = read_upload(files, fmt)
        assert [lead.name for lead in native] == list(names)
        assert all(lead.rate_hz == rate for lead in native)
        np.testing.assert_allclose(
            np.array([lead.samples for lead in native]).T * scale, mv, atol=1e-9
        )
        prepared = prepare_upload(native)
        assert prepared.original is native
        assert prepared.model_input_mv.shape == (12, 1000)
        results.append(prepared.model_input_mv)
    for result in results[1:]:
        np.testing.assert_allclose(result, results[0], atol=1e-6)
    if rate == 100:
        np.testing.assert_allclose(results[0], mv[:, ::-1].T, atol=1e-6)


def test_500_hz_low_pass_preserves_time_origin_and_rejects_alias():
    time = np.arange(5000) / 500
    signal = np.sin(2 * np.pi * 8 * time) + np.sin(2 * np.pi * 80 * time)
    original = tuple(Lead(name, signal.copy(), 500, "mV") for name in LEAD_ORDER)
    result = prepare_upload(original)
    np.testing.assert_array_equal(original[0].samples, signal)
    np.testing.assert_allclose(
        result.model_input_mv[0, 20:-20],
        np.sin(2 * np.pi * 8 * time[::5])[20:-20],
        atol=0.005,
    )


def test_csv_timing_names_and_units():
    with pytest.raises(ValueError, match="irregular_sampling"):
        read_upload({"a.csv": b"time_s,I [mV]\n0,1\n0.01,2\n0.022,3"}, "csv")
    with pytest.raises(ValueError, match="missing_column_unit"):
        read_upload({"a.csv": b"time_s,I\n0,1\n0.01,2"}, "csv")
    original = read_upload({"a.csv": b"time_s,I [unknown]\n0,1\n0.01,2"}, "csv")
    flags = {f.reason: f.leads for f in prepare_upload(original).flags}
    assert flags["unknown_unit"] == ("I",)
    assert flags["missing_lead"] == LEAD_ORDER[1:]
    assert flags["unsupported_duration"] == ("I",)
    with pytest.raises(ValueError, match="unsupported_upload_format"):
        read_upload({"a.txt": b""}, "csv")
    with pytest.raises(ValueError, match="invalid_file_name"):
        read_upload({"folder/file.hea": b""}, "wfdb")


def test_dicom_padding_timing_and_unknown_units_block_scoring():
    signal = np.arange(1000, dtype=np.int16).reshape(-1, 1)
    signal[100] = -32768
    original = read_upload(
        {"a.dcm": dicom_bytes(signal, ["2:1"], unit="V/cm", skew=0.25)}, "dicom"
    )
    assert np.isnan(original[0].samples[100])
    assert original[0].skew_samples == 0.25
    flags = {f.reason for f in prepare_upload(original).flags}
    assert {"unknown_unit", "missing_lead", "channel_skew", "missing_samples"} <= flags
