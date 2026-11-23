import csv
import json
import subprocess
import sys
from io import StringIO
from pathlib import Path

import pytest

from vitrapulse.label_audit import write_label_audit
from vitrapulse.labels import (
    LABEL_ORDER,
    MAPPING_VERSION,
    map_labels,
    statement_targets,
)
from vitrapulse.ptbxl import read_metadata


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    (tmp_path / "scp_statements.csv").write_text(
        ",diagnostic,diagnostic_class,diagnostic_subclass\n"
        "NORM,1,NORM,NORM\nINJAS,1.0,MI,AMI\nISCAL,1,STTC,ISCA\n"
        "NST_,1,STTC,NST_\nIRBBB,1,CD,IRBBB\nLAFB,1,CD,LAFB/LPFB\n"
        "LVH,1,HYP,LVH\nANOTHER_HYP,1,HYP,LVH\nSR,,,\nFORM_ONLY,0,MI,AMI\n"
    )
    annotations = [
        {"INJAS": 15, "ISCAL": 50.0, "NST_": 100, "SR": 0},
        {"NORM": 100, "IRBBB": 0, "LAFB": 80},
        {"LVH": 100, "ANOTHER_HYP": 0},
        {"LVH": 0, "ANOTHER_HYP": 100},
        {"SR": 100, "FORM_ONLY": 100, "NEW_CODE": 50},
        {"NST_": 0, "NORM": 0, "SR": 100},
        {"IRBBB": 100, "LAFB": 100},
    ]
    with (tmp_path / "ptbxl_database.csv").open("w", newline="") as database:
        writer = csv.writer(database)
        writer.writerow(
            (
                "ecg_id",
                "patient_id",
                "strat_fold",
                "filename_lr",
                "filename_hr",
                "scp_codes",
            )
        )
        for ecg_id, codes in enumerate(annotations, 1):
            writer.writerow(
                (
                    ecg_id,
                    1,
                    1,
                    f"records100/00000/{ecg_id:05d}_lr",
                    f"records500/00000/{ecg_id:05d}_hr",
                    repr(codes),
                )
            )
    return tmp_path


@pytest.fixture
def audit(dataset: Path) -> tuple[dict, dict]:
    metadata = read_metadata(dataset)
    output = StringIO()
    report = write_label_audit(metadata, output)
    rows = {
        row["ecg_id"]: row for row in map(json.loads, output.getvalue().splitlines())
    }
    return rows, report


def test_multilabel_evidence_and_mask(audit: tuple[dict, dict]) -> None:
    rows, report = audit
    assert report["label_order"] == (
        "NORM",
        "MI",
        "ISCHEMIA",
        "STTC",
        "BBB",
        "OTHER_CD",
        "HYP",
    )
    assert rows[1]["labels"] == [0, 1, 1, 1, 0, 0, 0]
    assert rows[1]["mask"] == [1] * 7
    assert rows[1]["source_codes"] == {"INJAS": 15, "ISCAL": 50.0, "NST_": 100, "SR": 0}
    assert rows[2]["listed_targets"] == ["NORM", "BBB", "OTHER_CD"]
    assert rows[2]["labels"] == [1, 0, 0, 0, 0, 1, 0]
    assert rows[2]["mask"] == [1, 1, 1, 1, 0, 1, 1]
    assert rows[2]["norm_overlap"]
    assert rows[3]["labels"] == rows[4]["labels"] == [0, 0, 0, 0, 0, 0, 1]
    assert rows[3]["mask"] == rows[4]["mask"] == [1] * 7
    assert rows[7]["labels"] == [0, 0, 0, 0, 1, 1, 0]
    assert rows[7]["mask"] == [1] * 7
    assert rows[7]["exclusion_reason"] is None


@pytest.mark.parametrize(
    ("code", "target"),
    [("INJAS", "MI"), ("ISCAL", "ISCHEMIA"), ("NST_", "STTC")],
)
def test_individual_statement_output(dataset: Path, code: str, target: str) -> None:
    targets = statement_targets(read_metadata(dataset).statements)
    result = map_labels(repr({code: 50}), targets)
    assert result.listed_targets == (target,)
    assert result.labels[LABEL_ORDER.index(target)] == 1
    assert sum(result.labels) == 1


def test_audit_keeps_fully_masked_records(audit: tuple[dict, dict]) -> None:
    rows, _ = audit
    assert list(rows) == list(range(1, 8))
    assert all(row["mapping_version"] == MAPPING_VERSION for row in rows.values())
    assert rows[5]["exclusion_reason"] == "no_mapped_diagnosis"
    assert rows[5]["unknown_codes"] == ["NEW_CODE"]
    assert rows[6]["exclusion_reason"] == "only_unknown_likelihood"
    assert rows[6]["norm_overlap"]
    assert (
        rows[5]["mask"]
        == rows[6]["mask"]
        == rows[5]["labels"]
        == rows[6]["labels"]
        == [0] * 7
    )


def test_release_counts_and_review_flags(audit: tuple[dict, dict]) -> None:
    _, report = audit
    assert report["ecgs"] == 7
    assert report["listed"] == dict(
        zip(LABEL_ORDER, [2, 1, 1, 2, 2, 2, 2], strict=True)
    )
    assert report["usable_positives"] == dict(
        zip(LABEL_ORDER, [1, 1, 1, 1, 1, 2, 2], strict=True)
    )
    assert report["exclusions"] == {
        "no_mapped_diagnosis": 1,
        "only_unknown_likelihood": 1,
    }
    assert report["norm_overlaps"] == 2
    assert report["unknown_codes"] == {"NEW_CODE": 1}
    assert any(
        "changed scp_statements.csv" in issue for issue in report["review_issues"]
    )
    assert "Review unknown SCP codes" in report["review_issues"]


def test_failed_release_check_preserves_index(dataset: Path) -> None:
    index = dataset / "audit.jsonl"
    index.write_text("previous audit\n")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vitrapulse.label_audit",
            "--dataset-root",
            str(dataset),
            "--audit-index",
            str(index),
        ],
        cwd=dataset,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["unknown_codes"] == {"NEW_CODE": 1}
    assert index.read_text() == "previous audit\n"


@pytest.mark.parametrize(
    ("group", "subclass", "target"),
    [
        ("STTC", "ISC_", "ISCHEMIA"),
        ("STTC", "ISCI", "ISCHEMIA"),
        ("STTC", "STTC", "STTC"),
        ("CD", "CRBBB", "BBB"),
        ("CD", "ILBBB", "BBB"),
        ("CD", "CLBBB", "BBB"),
        ("CD", "IVCD", "OTHER_CD"),
    ],
)
def test_rules_follow_the_dictionary(group: str, subclass: str, target: str) -> None:
    row = {
        "diagnostic": "1.0",
        "diagnostic_class": group,
        "diagnostic_subclass": subclass,
    }
    assert statement_targets({"EXAMPLE": row}) == {"EXAMPLE": target}


def test_new_diagnostic_class_requires_review() -> None:
    row = {"diagnostic": "1.0", "diagnostic_class": "NEW", "diagnostic_subclass": ""}
    with pytest.raises(ValueError, match="Review diagnostic class 'NEW'"):
        statement_targets({"EXAMPLE": row})


@pytest.mark.parametrize(
    "source", ["not a dict", "[]", "{'MI': -1}", "{'MI': True}", "{'MI': '0'}"]
)
def test_invalid_source_annotation(source: str) -> None:
    with pytest.raises(ValueError, match="scp_codes|likelihood"):
        map_labels(source, {"MI": "MI"})
