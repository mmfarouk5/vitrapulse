import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from vitrapulse import kaggle_runner
from vitrapulse.bundle import load_bundle, metadata, save_bundle
from vitrapulse.demographics import FILENAME, build_demographics
from vitrapulse.evaluation import held_out, metrics, predict
from vitrapulse.experiment import load_experiment
from vitrapulse.kaggle import DATASET, PREPARED_SOURCE, prepare
from vitrapulse.model import BaselineCNN, ECGDataset
from vitrapulse.models import build_model
from vitrapulse.models.baseline_cnn import DemographicCNN
from vitrapulse.preprocess import build_dataset
from vitrapulse.train import validation_loss

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/baseline_cnn_age_sex.toml"


@pytest.fixture
def prepared(tmp_path):
    raw, processed = tmp_path / "inputs/raw", tmp_path / "inputs/processed"
    kaggle_runner.synthetic_release(raw)
    build_dataset(raw, processed, verify_release=False)
    return raw / "ptbxl_database.csv", processed


def test_fitted_demographics_and_frozen_evaluation(prepared, tmp_path):
    source, processed = prepared
    sidecar = tmp_path / FILENAME
    summary = build_demographics(source, processed, sidecar)
    assert summary["records"] == 6
    before = sidecar.read_bytes()
    assert build_demographics(source, processed, sidecar) == summary
    assert sidecar.read_bytes() == before

    train = ECGDataset(processed, "train", demographics=sidecar)
    settings = train.demographic_settings
    assert settings["metadata_sha256"] == summary["metadata_sha256"]
    assert settings["age_mean"] == 66 and settings["age_std"] == 24
    assert train[0][-1].tolist() == [1.0, 1.0]
    assert train[1][-1].tolist() == [-1.0, 0.0]
    assert len(ECGDataset(processed, "train")[0]) == 4
    with pytest.raises(ValueError, match="fitted training"):
        ECGDataset(processed, "validation", demographics=sidecar)
    validation = ECGDataset(
        processed, "validation", demographics=sidecar, demographic_settings=settings
    )
    assert validation[0][-1].tolist() == pytest.approx([(43 - 66) / 24, 1])

    config = load_experiment(CONFIG)
    baseline_config = load_experiment(ROOT / "configs/baseline_cnn.toml")
    assert config.model == baseline_config.model
    assert all(
        config.training[key] == value for key, value in baseline_config.training.items()
    )
    model = build_model(config.architecture, config.model).eval()
    assert isinstance(model, DemographicCNN)
    assert model.project[0].in_features == 130
    validation_loader = torch.utils.data.DataLoader(validation, batch_size=2)
    signal, labels, _, _, features = next(iter(validation_loader))
    with torch.inference_mode():
        fixed = model(signal, features)
        expected = torch.nn.functional.binary_cross_entropy_with_logits(fixed, labels)
    assert validation_loss(model, validation_loader, "cpu") == pytest.approx(
        expected.item()
    )

    bundle = tmp_path / "candidate.pt"
    thresholds = [0.5] * 7
    meta = metadata(
        thresholds, train.dataset_version, "fixture", model=model, demographics=settings
    )
    save_bundle(bundle, model, meta)
    restored, loaded = load_bundle(bundle)
    assert loaded == meta
    with torch.inference_mode():
        torch.testing.assert_close(restored(signal, features), fixed, rtol=0, atol=0)

    baseline = tmp_path / "baseline.json"
    baseline_scores = predict(BaselineCNN(), ECGDataset(processed, "test"))
    baseline.write_text(json.dumps(metrics(baseline_scores, thresholds)))
    report_path = tmp_path / "evaluation/test.json"
    with pytest.raises(ValueError, match="requires a demographic file"):
        held_out(processed, bundle, report_path, 4, 42)
    held_out(
        processed,
        bundle,
        report_path,
        4,
        42,
        demographics=sidecar,
        baseline_report=baseline,
    )
    report = json.loads(report_path.read_text())
    previous = json.loads(baseline.read_text())
    expected_ap = (
        report["macro"]["average_precision"]["value"]
        - previous["macro"]["average_precision"]["value"]
    )
    assert (
        report["baseline_comparison"]["macro_delta"]["average_precision"] == expected_ap
    )
    sidecar.write_bytes(before + b"\n")
    with pytest.raises(ValueError, match="checksum differs from training"):
        held_out(processed, bundle, report_path, 4, 42, demographics=sidecar)
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="prepared dataset source"):
        build_demographics(source, processed, sidecar)


def test_kaggle_stages_metadata_before_training(prepared, tmp_path, monkeypatch):
    source, processed = prepared
    staged = prepare(ROOT, tmp_path / "job", "testowner/age-sex", config=CONFIG)
    assert staged["kernel"]["machine_shape"] == "NvidiaTeslaT4"
    assert staged["kernel"]["dataset_sources"] == [DATASET]
    assert staged["kernel"]["kernel_sources"] == [PREPARED_SOURCE]
    assert [command[1] for command in staged["commands"]] == [
        "vitrapulse.demographics",
        "vitrapulse.train",
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vitrapulse.kaggle_runner",
            "--input-root",
            str(processed.parent),
            "--output",
            str(tmp_path / "working"),
            "--code-revision",
            "fixture",
            "--config",
            str(CONFIG),
        ],
    )
    process = MagicMock()
    process.return_value.__enter__.return_value.wait.return_value = 0
    monkeypatch.setattr(kaggle_runner.subprocess, "Popen", process)
    kaggle_runner.main()
    build, train = [call.args[0] for call in process.call_args_list]
    assert build[2:5] == ["vitrapulse.demographics", "--metadata-csv", str(source)]
    assert train[2:5] == ["vitrapulse.train", "--dataset", str(processed)]
    assert (
        train[train.index("--demographics") + 1] == build[build.index("--output") + 1]
    )
