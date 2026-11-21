import ast
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import wfdb  # type: ignore[import-untyped]

from vitrapulse.data import ptbxl

LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")


def _pin_fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = root / "SHA256SUMS.txt"
    entries = [
        f"{sha256(path.read_bytes()).hexdigest()} {path.relative_to(root).as_posix()}\n"
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != index
    ]
    contents = "".join(entries).encode()
    index.write_bytes(contents)
    monkeypatch.setattr(ptbxl, "_RELEASE_CHECKSUM", sha256(contents).hexdigest())


@pytest.fixture
def raw_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "raw"
    for rate, suffix in ((100, "lr"), (500, "hr")):
        directory = root / f"records{rate}" / "00000"
        directory.mkdir(parents=True)
        for ecg_id in (1, 2):
            samples = np.arange(10 * rate)[:, None] + np.arange(12)[None, :] + ecg_id
            wfdb.wrsamp(
                f"{ecg_id:05d}_{suffix}",
                fs=rate,
                units=["mV"] * 12,
                sig_name=list(LEADS),
                d_signal=samples,
                fmt=["16"] * 12,
                adc_gain=[1000] * 12,
                baseline=[0] * 12,
                write_dir=str(directory),
            )
    with (root / "ptbxl_database.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "ecg_id",
                "patient_id",
                "strat_fold",
                "scp_codes",
                "filename_lr",
                "filename_hr",
            ]
        )
        writer.writerow(
            [
                2,
                "52.0",
                10,
                "{'IMI': 100.0}",
                "records100/00000/00002_lr",
                "records500/00000/00002_hr",
            ]
        )
        writer.writerow(
            [
                1,
                "51.0",
                9,
                "{'NORM': 100.0, 'SR': 0.0}",
                "records100/00000/00001_lr",
                "records500/00000/00001_hr",
            ]
        )
    (root / "scp_statements.csv").write_text("code\nNORM\nSR\nIMI\n", encoding="utf-8")
    _pin_fixture(root, monkeypatch)
    return root


def test_manifest_is_reproducible_and_matches_wfdb(raw_dataset: Path) -> None:
    output = raw_dataset.parent / "processed" / "manifest.json"
    first = ptbxl.import_ptbxl(raw_dataset, output)
    payload = output.read_bytes()
    assert first == {"ecg_count": 2, "manifest_sha256": sha256(payload).hexdigest()}
    assert ptbxl.import_ptbxl(raw_dataset, output, workers=2) == first
    assert output.read_bytes() == payload

    manifest = json.loads(payload)
    assert manifest["dataset_version"] == "1.0.3"
    assert manifest["lead_order"] == list(LEADS)
    assert manifest["units"] == "mV"
    assert [entry["ecg_id"] for entry in manifest["records"]] == [1, 2]
    with (raw_dataset / "ptbxl_database.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        source = {int(row["ecg_id"]): row for row in csv.DictReader(handle)}
    for entry in manifest["records"]:
        row = source[entry["ecg_id"]]
        assert entry["patient_id"] == int(float(row["patient_id"]))
        assert entry["strat_fold"] == int(row["strat_fold"])
        assert entry["scp_codes"] == ast.literal_eval(row["scp_codes"])
        for rate, suffix in ((100, "lr"), (500, "hr")):
            waveform = entry["waveforms"][str(rate)]
            record_path = row[f"filename_{suffix}"]
            assert waveform["sampling_rate_hz"] == rate
            assert waveform["shape"] == [12, rate * 10]
            for key, extension in (("header", "hea"), ("signal", "dat")):
                path = f"{record_path}.{extension}"
                assert waveform[key] == {
                    "path": path,
                    "sha256": sha256((raw_dataset / path).read_bytes()).hexdigest(),
                }
            signal = ptbxl.read_waveform(raw_dataset / record_path, rate)
            source_signal, _ = wfdb.rdsamp(str(raw_dataset / record_path))
            np.testing.assert_array_equal(signal, source_signal.T)


def test_other_wfdb_encodings_use_the_standard_reader(tmp_path: Path) -> None:
    samples = (np.arange(1000)[:, None] + np.arange(12)[None, :]) % 100
    wfdb.wrsamp(
        "other",
        fs=100,
        units=["mV"] * 12,
        sig_name=list(LEADS),
        d_signal=samples,
        fmt=["80"] * 12,
        adc_gain=[1000] * 12,
        baseline=[0] * 12,
        write_dir=str(tmp_path),
    )
    path = tmp_path / "other"
    digest = sha256(path.with_suffix(".dat").read_bytes()).hexdigest()
    signal = ptbxl.read_waveform(path, 100, signal_sha256=digest)
    expected, _ = wfdb.rdsamp(str(path))
    np.testing.assert_array_equal(signal, expected.T)


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    [
        (" 100 1000", " 500 1000", "sample rate or shape"),
        (" 100 1000", " 100 999", "sample rate or shape"),
        (" AVR\n", " AVL\n", "lead order"),
        ("/mV ", "/uV ", "Expected mV"),
        ("00001_lr.dat ", "00002_lr.dat ", "signal file reference"),
    ],
)
def test_rejects_invalid_wfdb_headers(
    raw_dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    replacement: str,
    message: str,
) -> None:
    header = raw_dataset / "records100/00000/00001_lr.hea"
    header.write_text(header.read_text().replace(original, replacement))
    _pin_fixture(raw_dataset, monkeypatch)

    output = raw_dataset.parent / "manifest.json"
    with pytest.raises(ptbxl.PtbxlImportError, match=message):
        ptbxl.import_ptbxl(raw_dataset, output)
    assert not output.exists()


def test_rejects_pair_linked_to_a_different_ecg(
    raw_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata = raw_dataset / "ptbxl_database.csv"
    metadata.write_text(metadata.read_text().replace("00001_hr", "00002_hr"))
    _pin_fixture(raw_dataset, monkeypatch)
    with pytest.raises(ptbxl.PtbxlImportError, match="Broken 500 Hz pair at ECG 1"):
        ptbxl.import_ptbxl(raw_dataset, raw_dataset.parent / "manifest.json")


def test_failed_reimport_preserves_manifest(raw_dataset: Path) -> None:
    output = raw_dataset.parent / "manifest.json"
    ptbxl.import_ptbxl(raw_dataset, output)
    original = output.read_bytes()
    signal = raw_dataset / "records500/00000/00001_hr.dat"
    data = signal.read_bytes()
    signal.write_bytes(bytes([data[0] ^ 1]) + data[1:])

    with pytest.raises(ptbxl.PtbxlImportError, match="release checksum mismatch"):
        ptbxl.import_ptbxl(raw_dataset, output, workers=2)
    assert output.read_bytes() == original


def test_rejects_patient_in_multiple_folds(
    raw_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata = raw_dataset / "ptbxl_database.csv"
    metadata.write_text(metadata.read_text().replace("51.0", "52.0"))
    _pin_fixture(raw_dataset, monkeypatch)
    with pytest.raises(ptbxl.PtbxlImportError, match="patient fold assignment"):
        ptbxl.import_ptbxl(raw_dataset, raw_dataset.parent / "manifest.json")
