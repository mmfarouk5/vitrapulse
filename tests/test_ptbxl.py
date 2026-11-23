import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from vitrapulse.ptbxl import read_metadata


def _row(ecg_id: int, patient_id: str, fold: int) -> dict[str, str]:
    bucket = ecg_id // 1000 * 1000
    return {
        "ecg_id": str(ecg_id),
        "patient_id": patient_id,
        "strat_fold": str(fold),
        "filename_lr": f"records100/{bucket:05d}/{ecg_id:05d}_lr",
        "filename_hr": f"records500/{bucket:05d}/{ecg_id:05d}_hr",
        "scp_codes": "{'NORM': 100.0, 'SR': 0.0}",
    }


def _write_database(root: Path, rows: list[dict[str, str]]) -> None:
    with (root / "ptbxl_database.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    root = tmp_path / "mounted-release"
    root.mkdir()
    (root / "scp_statements.csv").write_text(
        ",description,diagnostic,diagnostic_class,diagnostic_subclass\n"
        "NORM,normal,1.0,NORM,NORM\nSR,sinus rhythm,,,\n"
    )
    # One patient may have several ECGs, even in different training folds.
    _write_database(
        root,
        [
            _row(1000 + fold, "12.0" if fold <= 8 else str(12 + fold), fold)
            for fold in range(1, 11)
        ],
    )
    return root


def test_indexes_all_folds_and_preserves_both_tables(dataset: Path) -> None:
    metadata = read_metadata(dataset)
    assert metadata.release == "1.0.3"
    assert set(metadata.records) == set(range(1001, 1011))
    splits = [metadata.records[i].split for i in range(1001, 1011)]
    assert splits == ["train"] * 8 + ["validation", "test"]
    record = metadata.records[1008]
    assert (record.ecg_id, record.patient_id, record.strat_fold) == (1008, 12, 8)
    assert record.filename_lr == "records100/01000/01008_lr"
    assert record.filename_hr == "records500/01000/01008_hr"
    assert record.scp_codes == "{'NORM': 100.0, 'SR': 0.0}"
    assert set(metadata.statements) == {"NORM", "SR"}
    assert metadata.statements["NORM"]["diagnostic"] == "1.0"
    assert metadata.statements["SR"]["description"] == "sinus rhythm"
    assert metadata.csv_sha256 == {
        name: hashlib.sha256((dataset / name).read_bytes()).hexdigest()
        for name in ("ptbxl_database.csv", "scp_statements.csv")
    }


@pytest.mark.parametrize("name", ["ptbxl_database.csv", "scp_statements.csv"])
def test_missing_table_names_the_file(dataset: Path, name: str) -> None:
    (dataset / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        read_metadata(dataset)


def test_duplicate_ecg_id(dataset: Path) -> None:
    _write_database(dataset, [_row(1, "11", 1), _row(1, "12", 1)])
    with pytest.raises(ValueError, match="duplicate ecg_id"):
        read_metadata(dataset)


def test_rejects_truncated_statement_row(dataset: Path) -> None:
    with (dataset / "scp_statements.csv").open("a") as table:
        table.write("INCOMPLETE,description\n")
    with pytest.raises(
        ValueError, match=r"scp_statements.csv line 4: wrong number of fields"
    ):
        read_metadata(dataset)


@pytest.mark.parametrize("fold", ["0", "11", "1.5", "", "train"])
def test_invalid_fold(dataset: Path, fold: str) -> None:
    _write_database(dataset, [_row(1, "11", 1) | {"strat_fold": fold}])
    with pytest.raises(ValueError, match="strat_fold"):
        read_metadata(dataset)


@pytest.mark.parametrize("first,second", [(1, 9), (8, 10), (9, 10)])
def test_patient_cannot_cross_splits(dataset: Path, first: int, second: int) -> None:
    _write_database(dataset, [_row(1, "12.0", first), _row(2, "12", second)])
    with pytest.raises(ValueError, match="patient appears in both"):
        read_metadata(dataset)


@pytest.mark.parametrize(
    "field,path",
    [
        ("filename_hr", "records500/00000/00002_hr"),
        ("filename_lr", "records100/01000/00001_lr"),
        ("filename_lr", "records500/00000/00001_hr"),
    ],
)
def test_paths_must_identify_the_same_ecg_and_rate(
    dataset: Path, field: str, path: str
) -> None:
    _write_database(dataset, [_row(1, "11", 1) | {field: path}])
    with pytest.raises(ValueError, match=field):
        read_metadata(dataset)


def test_full_release_audit_reports_counts_and_fails_on_subset(dataset: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "vitrapulse.ptbxl", "--dataset-root", str(dataset)],
        cwd=dataset.parent,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "PTB-XL 1.0.3 expects 18869 patients" in result.stderr
    audit = json.loads(result.stdout)
    assert (audit["ecgs"], audit["patients"], audit["statements"]) == (10, 3, 2)
    assert audit["ecgs_by_split"] == {"train": 8, "validation": 1, "test": 1}
