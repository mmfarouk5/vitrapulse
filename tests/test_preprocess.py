import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import wfdb

from vitrapulse import preprocess
from vitrapulse.signals import LEAD_ORDER


def synthetic_counts(ecg_id: int) -> np.ndarray:
    counts = np.arange(12000).reshape(1000, 12) % 151 + ecg_id
    if ecg_id == 1:
        counts[10:15, 1] = 1000
    if ecg_id == 4:
        counts[:, 0] = 0
    return counts


@pytest.fixture
def release(tmp_path: Path) -> Path:
    root = tmp_path / "raw"
    shutil.copytree(Path(__file__).parent / "fixtures" / "preprocess", root)
    directory = root / "records100" / "00000"
    directory.mkdir(parents=True)
    for ecg_id in (1, 2, 4, 5, 6):
        wfdb.wrsamp(
            f"{ecg_id:05d}_lr",
            fs=100,
            units=["mV"] * 12,
            sig_name=list(LEAD_ORDER),
            fmt=["16"] * 12,
            d_signal=synthetic_counts(ecg_id),
            adc_gain=[1000] * 12,
            baseline=[0] * 12,
            write_dir=str(directory),
        )
    (directory / "00006_lr.dat").write_bytes(b"")
    return root


def test_fixture_command_and_repeatability(release: Path, tmp_path: Path) -> None:
    output = tmp_path / "processed"
    command = [
        sys.executable,
        "-m",
        "vitrapulse.preprocess",
        "--dataset-root",
        str(release),
        "--fixture",
        "--output-dir",
        str(output),
    ]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    log = json.loads(first.stdout.splitlines()[-1])
    assert log["correlation_id"] and "Completed 6 ECGs" in log["message"]
    files = {file.name: file.read_bytes() for file in output.iterdir()}
    assert set(files) == {"manifest.json", "index.jsonl", "signals.f32"}
    repeat = tmp_path / "repeat"
    subprocess.run([*command[:-1], str(repeat)], check=True)
    assert files == {file.name: file.read_bytes() for file in repeat.iterdir()}

    manifest = json.loads(files["manifest.json"])
    assert manifest["release_counts_verified"] is False
    assert manifest["label_order"] == [
        "NORM",
        "MI",
        "ISCHEMIA",
        "STTC",
        "BBB",
        "OTHER_CD",
        "HYP",
    ]
    assert manifest["label_exclusions"] == {
        "no_mapped_diagnosis": 1,
        "only_unknown_likelihood": 1,
    }
    assert manifest["waveform_flags"] == {
        "possible_clipping": 1,
        "constant_lead": 1,
        "missing_wfdb_pair": 1,
        "invalid_wfdb_record": 1,
    }
    for split, expected in {
        "train": (2, 1, 2, 1, 0, 0),
        "validation": (2, 1, 0, 0, 1, 1),
        "test": (2, 2, 1, 1, 0, 1),
    }.items():
        assert manifest["by_split"][split] == dict(
            zip(
                (
                    "records",
                    "label_eligible",
                    "scoring_eligible",
                    "supervised_eligible",
                    "manual_review",
                    "unreadable",
                ),
                expected,
                strict=True,
            )
        )

    rows = [json.loads(line) for line in files["index.jsonl"].splitlines()]
    assert [row["ecg_id"] for row in rows] == list(range(1, 7))
    assert [row["signal_row"] for row in rows] == [0, 1, None, None, 2, None]
    assert [row["supervised_eligible"] for row in rows] == [
        True,
        False,
        False,
        False,
        True,
        False,
    ]
    assert [row["waveform_decision"] for row in rows] == [
        "score",
        "score",
        "unreadable",
        "manual_review",
        "score",
        "unreadable",
    ]
    first_row = rows[0]
    assert (first_row["patient_id"], first_row["strat_fold"], first_row["split"]) == (
        10,
        1,
        "train",
    )
    assert first_row["filename_lr"] == "records100/00000/00001_lr"
    assert first_row["source_codes"] == {"NORM": 100, "MI": 0}
    assert first_row["norm_overlap"]
    assert first_row["labels"] == [1, 0, 0, 0, 0, 0, 0]
    assert first_row["mask"] == [1, 0, 1, 1, 1, 1, 1]
    assert rows[1]["mask"] == rows[2]["mask"] == [0] * 7
    assert rows[3]["quality_flags"] == [
        {"reason": "constant_lead", "leads": ["I"], "blocks_scoring": True}
    ]
    assert first_row["quality_flags"] == [
        {"reason": "possible_clipping", "leads": ["II"], "blocks_scoring": False}
    ]
    info = manifest["signals"]
    assert info["shape"] == [3, 12, 1000] and info["lead_order"] == list(LEAD_ORDER)
    signals = np.fromfile(output / info["path"], dtype=info["dtype"]).reshape(
        info["shape"]
    )
    for row in rows:
        assert row["mapping_version"] == manifest["mapping_version"]
        assert row["preprocessing_version"] == manifest["preprocessing_version"]
        if row["signal_row"] is None:
            assert row["signal_path"] is None
            continue
        assert row["signal_path"] == info["path"]
        expected = (synthetic_counts(row["ecg_id"]).T / 1000).astype(np.float32)
        np.testing.assert_array_equal(signals[row["signal_row"]], expected)


def test_interrupt_leaves_only_complete_builds(
    release: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    existing = tmp_path / "completed"
    missing = tmp_path / "new"
    preprocess.build_dataset(release, existing, verify_release=False)
    previous = {file.name: file.read_bytes() for file in existing.iterdir()}
    prepare = preprocess.prepare_ptbxl_record

    def interrupted(root, record):
        if record.ecg_id == 2:
            raise KeyboardInterrupt
        return prepare(root, record)

    monkeypatch.setattr(preprocess, "prepare_ptbxl_record", interrupted)
    for output in (existing, missing):
        with pytest.raises(KeyboardInterrupt):
            preprocess.build_dataset(release, output, verify_release=False)
    assert not missing.exists()
    assert previous == {file.name: file.read_bytes() for file in existing.iterdir()}


def test_changed_inputs_cannot_overwrite_dataset(release: Path, tmp_path: Path) -> None:
    output = tmp_path / "completed"
    preprocess.build_dataset(release, output, verify_release=False)
    original = {file.name: file.read_bytes() for file in output.iterdir()}
    (release / "records100/00000/00005_lr.hea").unlink()
    with pytest.raises(ValueError, match="choose a new --output-dir"):
        preprocess.build_dataset(release, output, verify_release=False)
    assert original == {file.name: file.read_bytes() for file in output.iterdir()}


def test_release_check_rejects_fixture(release: Path, tmp_path: Path) -> None:
    output = tmp_path / "processed"
    with pytest.raises(ValueError, match="statement dictionary"):
        preprocess.build_dataset(release, output)
    assert not output.exists()


def test_release_count_mismatch_prevents_publication(
    release: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "processed"
    metadata = preprocess.read_metadata(release)
    monkeypatch.setattr(
        preprocess, "DICTIONARY_SHA256", metadata.csv_sha256["scp_statements.csv"]
    )
    with pytest.raises(ValueError, match="EDA mismatch"):
        preprocess.build_dataset(release, output)
    assert not output.exists()


def test_unknown_wfdb_format_is_counted(release: Path, tmp_path: Path) -> None:
    header = release / "records100/00000/00005_lr.hea"
    header.write_text(header.read_text().replace(".dat 16 ", ".dat 999 "))
    manifest = preprocess.build_dataset(
        release, tmp_path / "processed", verify_release=False
    )
    assert manifest["by_split"]["test"]["unreadable"] == 2
    assert manifest["waveform_flags"]["invalid_wfdb_record"] == 2
