import csv
from pathlib import Path

from vitrapulse.data.mapping import load_mapping
from vitrapulse.data.pipeline import build_dataset
from vitrapulse.data.reporting import build_distribution_report


def write_scp_statements(path: Path) -> None:
    fieldnames = [
        "",
        "description",
        "diagnostic",
        "form",
        "rhythm",
        "diagnostic_class",
        "diagnostic_subclass",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for entry in load_mapping():
            writer.writerow(
                {
                    "": entry.source_code,
                    "description": entry.source_code,
                    "diagnostic": "1.0",
                    "diagnostic_class": entry.diagnostic_class,
                    "diagnostic_subclass": entry.diagnostic_subclass,
                }
            )
        writer.writerow({"": "SR", "description": "sinus rhythm", "rhythm": "1.0"})


def write_metadata(path: Path) -> None:
    fieldnames = [
        "ecg_id",
        "patient_id",
        "scp_codes",
        "strat_fold",
        "filename_lr",
        "filename_hr",
        "baseline_drift",
        "static_noise",
        "burst_noise",
        "electrodes_problems",
        "pacemaker",
    ]
    rows = [
        {
            "ecg_id": "1",
            "patient_id": "10.0",
            "scp_codes": "{'NORM': 100.0, 'SR': 0.0}",
            "strat_fold": "1",
            "filename_lr": "records100/1_lr",
            "filename_hr": "records500/1_hr",
        },
        {
            "ecg_id": "2",
            "patient_id": "20.0",
            "scp_codes": "{'IMI': 100.0, 'CRBBB': 100.0}",
            "strat_fold": "9",
            "filename_lr": "records100/2_lr",
            "filename_hr": "records500/2_hr",
            "static_noise": "V1",
        },
        {
            "ecg_id": "3",
            "patient_id": "30.0",
            "scp_codes": "{'NORM': 100.0, 'LVH': 100.0}",
            "strat_fold": "10",
            "filename_lr": "records100/3_lr",
            "filename_hr": "records500/3_hr",
        },
        {
            "ecg_id": "4",
            "patient_id": "40.0",
            "scp_codes": "{'NDT': 0.0, 'SR': 0.0}",
            "strat_fold": "2",
            "filename_lr": "records100/4_lr",
            "filename_hr": "records500/4_hr",
        },
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_pipeline_is_repeatable_and_reports_required_evidence(tmp_path: Path) -> None:
    write_scp_statements(tmp_path / "scp_statements.csv")
    write_metadata(tmp_path / "ptbxl_database.csv")

    first_bundle = build_dataset(tmp_path, verify_checksums=False)
    second_bundle = build_dataset(tmp_path, verify_checksums=False)
    first = build_distribution_report(first_bundle)
    second = build_distribution_report(second_bundle)

    assert first == second
    assert first["target_matrix_sha256"] == second["target_matrix_sha256"]
    assert first["dataset_counts"] == {
        "raw_ecg_count": 4,
        "raw_patient_count": 4,
        "included_ecg_count": 3,
        "included_patient_count": 3,
        "excluded_ecg_count": 1,
        "norm_conflicts": 1,
    }
    assert first["exclusions"] == {"no_positive_diagnostic_label": 1}
    assert first["patient_split_overlap_count"] == 0
    assert first["clinical_review"]["status"] == "open"
    assert "support_assessment" in first
