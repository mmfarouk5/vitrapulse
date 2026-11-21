import json
from pathlib import Path
from typing import cast

import pytest

from vitrapulse.data.ptbxl import (
    _RELEASE_CHECKSUM,
    DATASET_VERSION,
    LEAD_ORDER,
    EcgEntry,
    ImportManifest,
    sha256_file,
)
from vitrapulse.data.targets import assign_splits, build_targets, load_targets
from vitrapulse.labels.mapping import load_mapping


@pytest.fixture
def imported_dataset(tmp_path: Path) -> tuple[Path, Path, ImportManifest]:
    root = tmp_path / "raw"
    root.mkdir()
    catalog = root / "scp_statements.csv"
    catalog.write_text(
        ",diagnostic,diagnostic_class,diagnostic_subclass\n"
        + "".join(
            f"{entry.source_code},1,{entry.diagnostic_class},{entry.diagnostic_subclass}\n"
            for entry in load_mapping()
        )
        + "SR,0,,\n"
    )
    rows: list[EcgEntry] = [
        {
            "ecg_id": 1,
            "patient_id": 11,
            "strat_fold": 1,
            "scp_codes": {"NORM": 100, "IMI": 80, "NDT": 0},
            "waveforms": {},
        },
        {
            "ecg_id": 2,
            "patient_id": 12,
            "strat_fold": 8,
            "scp_codes": {"ISCAL": 100, "NDT": 50},
            "waveforms": {},
        },
        {
            "ecg_id": 3,
            "patient_id": 13,
            "strat_fold": 9,
            "scp_codes": {"NORM": 100},
            "waveforms": {},
        },
        {
            "ecg_id": 4,
            "patient_id": 14,
            "strat_fold": 10,
            "scp_codes": {"SR": 0},
            "waveforms": {},
        },
    ]
    source: ImportManifest = {
        "schema_version": 1,
        "dataset": "PTB-XL",
        "dataset_version": DATASET_VERSION,
        "release_checksum_index_sha256": _RELEASE_CHECKSUM,
        "lead_order": LEAD_ORDER,
        "units": "mV",
        "scp_statements": {
            "path": "scp_statements.csv",
            "sha256": sha256_file(catalog),
        },
        "metadata": {"path": "ptbxl_database.csv", "sha256": ""},
        "records": rows,
    }
    manifest = tmp_path / "import.json"
    manifest.write_text(json.dumps(source))
    return root, manifest, source


def test_build_targets_preserves_masks_and_records_counts(
    tmp_path: Path, imported_dataset: tuple[Path, Path, ImportManifest]
) -> None:
    root, manifest, _ = imported_dataset
    output = tmp_path / "targets"
    digest = build_targets(root, manifest, output)
    assert build_targets(root, manifest, output) == digest
    assert sha256_file(output / "manifest.json") == digest
    splits, targets, verified_digest = load_targets(
        output, import_sha256=sha256_file(manifest)
    )
    assert verified_digest == digest
    assert [row["split"] for row in splits] == ["train", "train", "validation", "test"]
    assert not targets[0]["mask"][0] and targets[0]["norm_conflict"]
    assert not targets[0]["mask"][3]
    assert targets[1]["values"][2:4] == [1, 1]
    assert targets[3]["exclusion_reason"] == "no_positive_diagnostic_label"
    counts = json.loads((output / "class-counts.json").read_text())["splits"]
    assert counts["train"]["retained_class_counts"]["NORM"] == {
        "positive": 0,
        "negative": 1,
        "unknown": 1,
    }
    assert counts["train"]["retained_class_counts"]["STTC"] == {
        "positive": 1,
        "negative": 0,
        "unknown": 1,
    }
    assert counts["test"]["all_class_counts"]["NORM"]["unknown"] == 1
    assert counts["test"]["retained"] == 0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"strat_fold": 11}, "Invalid official fold"),
        ({"strat_fold": True}, "Invalid official fold"),
        ({"ecg_id": 1, "strat_fold": 9}, "Duplicate split assignment"),
        ({"patient_id": 11, "strat_fold": 9}, "Patient appears in multiple splits"),
    ],
)
def test_rejects_invalid_split_assignments(
    imported_dataset: tuple[Path, Path, ImportManifest],
    changes: dict[str, int],
    message: str,
) -> None:
    _, _, manifest = imported_dataset
    first, second = manifest["records"][:2]
    with pytest.raises(ValueError, match=message):
        assign_splits([first, cast(EcgEntry, {**second, **changes})])


def test_targets_fail_on_stale_mapping_and_damaged_artifact(
    tmp_path: Path,
    imported_dataset: tuple[Path, Path, ImportManifest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, manifest, _ = imported_dataset
    output = tmp_path / "targets"
    build_targets(root, manifest, output)
    source_sha = sha256_file(manifest)
    with monkeypatch.context() as patch:
        patch.setattr(
            "vitrapulse.data.targets._mapping_fingerprint", lambda entries: "changed"
        )
        with pytest.raises(ValueError, match="Stale or incompatible target artifact"):
            load_targets(output, import_sha256=source_sha)
    (output / "targets.json").write_text("[]")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_targets(output, import_sha256=source_sha)
    with pytest.raises(ValueError, match="use a new version directory"):
        build_targets(root, manifest, output)
    assert (output / "targets.json").read_text() == "[]"


def test_preprocessing_preserves_pairs_and_fits_on_training_only(
    tmp_path: Path,
    imported_dataset: tuple[Path, Path, ImportManifest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    import wfdb  # type: ignore[import-untyped]

    from vitrapulse.data import preprocessing
    from vitrapulse.data.preprocessing import build_preprocessing, load_preprocessing

    root, manifest, source = imported_dataset
    metadata = root / "ptbxl_database.csv"
    metadata.write_text(
        "ecg_id,electrodes_problems,static_noise,burst_noise,baseline_drift\n"
        "1,,,,\n2,,,,\n3,,yes,yes,\n4,,,,\n"
    )
    source["metadata"]["sha256"] = sha256_file(metadata)
    for entry in source["records"]:
        ecg_id = entry["ecg_id"]
        for rate, suffix in ((100, "lr"), (500, "hr")):
            folder = root / f"records{rate}" / "00000"
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{ecg_id:05d}_{suffix}"
            time = np.arange(10 * rate) / rate
            signal = 0 * time if ecg_id == 2 else np.sin(2 * np.pi * 4 * time)
            digital = np.tile(
                np.rint(signal * 1000 + (9000 if ecg_id == 3 else 0))[:, None], (1, 12)
            ).astype(int)
            wfdb.wrsamp(
                name,
                fs=rate,
                units=["mV"] * 12,
                sig_name=list(LEAD_ORDER),
                d_signal=digital,
                fmt=["16"] * 12,
                adc_gain=[1000] * 12,
                baseline=[0] * 12,
                write_dir=str(folder),
            )
            header = folder / f"{name}.hea"
            data = folder / f"{name}.dat"
            entry["waveforms"][str(rate)] = {
                "sampling_rate_hz": rate,
                "shape": (12, rate * 10),
                "header": {
                    "path": str(header.relative_to(root)),
                    "sha256": sha256_file(header),
                },
                "signal": {
                    "path": str(data.relative_to(root)),
                    "sha256": sha256_file(data),
                },
            }
    manifest.write_text(json.dumps(source))
    target_dir = tmp_path / "targets"
    build_targets(root, manifest, target_dir)
    output = tmp_path / "preprocessing"
    digest = build_preprocessing(root, manifest, target_dir, output)
    assert build_preprocessing(root, manifest, target_dir, output, workers=2) == digest
    dataset = load_preprocessing(root, manifest, target_dir, output)
    assert dataset.manifest_sha256 == digest
    assert dataset.eligible_ids("train", "raw") == [1, 2]
    assert dataset.eligible_ids("train", "quality-screened") == [1, 2]
    assert "all_leads_flat" in dataset.quality["2"]["by_rate"]["100"]
    assert dataset.quality["3"]["source_flags"] == ["static_noise", "burst_noise"]
    for rate in (100, 500):
        raw = dataset.waveform(3, rate, "raw")
        assert raw.shape == (12, 10 * rate)
        assert raw.mean() == pytest.approx(9.0)
        np.testing.assert_allclose(
            dataset.normalization[str(rate)]["raw"].mean_mv, 0, atol=1e-12
        )
        assert dataset.waveform(3, rate, "raw", normalized=True).mean() > 15
        np.testing.assert_array_equal(
            dataset.waveform(1, rate, "filtered"),
            dataset.waveform(1, rate, "quality-screened"),
        )

    monkeypatch.setattr(preprocessing, "APPROVED_SEVERE_RULES", ("all_leads_flat",))
    with pytest.raises(ValueError, match="recorded approval"):
        build_preprocessing(root, manifest, target_dir, tmp_path / "unapproved")
    monkeypatch.setattr(preprocessing, "QUALITY_APPROVAL", "synthetic test decision")
    screened = tmp_path / "screened"
    build_preprocessing(root, manifest, target_dir, screened)
    screened_dataset = load_preprocessing(root, manifest, target_dir, screened)
    assert screened_dataset.eligible_ids("train", "raw") == [1, 2]
    assert screened_dataset.eligible_ids("train", "quality-screened") == [1]
    assert screened_dataset.quality["2"]["screened_exclusion_reasons"] == [
        "all_leads_flat"
    ]
    for rate in (100, 500):
        with pytest.raises(ValueError, match="outside the requested cohort"):
            screened_dataset.waveform(2, rate, "quality-screened")
    report = json.loads((screened / "comparison.json").read_text())
    assert (
        report["quality_by_split"]["train"]["excluded_class_counts"]["ISCHEMIA"][
            "positive"
        ]
        == 1
    )
    assert (
        report["quality_by_split"]["train"]["excluded_class_counts"]["STTC"]["positive"]
        == 1
    )

    with pytest.raises(ValueError, match="Stale preprocessing artifact"):
        load_preprocessing(root, manifest, target_dir, output)
    broken = root / "records500/00000/00001_hr.dat"
    broken.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match=r"ECG 1, 500 Hz: Source checksum"):
        build_preprocessing(root, manifest, target_dir, screened)
    assert sha256_file(screened / "manifest.json") == screened_dataset.manifest_sha256
