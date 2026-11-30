import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from mlflow import MlflowClient

from vitrapulse import evaluation, kaggle_runner
from vitrapulse.bundle import fixture_bundle, load_bundle, metadata, save_bundle
from vitrapulse.evaluation import Predictions, bootstrap, fit_thresholds, metrics
from vitrapulse.kaggle import PREPARED_SOURCE, prepare
from vitrapulse.kaggle_runner import synthetic_release
from vitrapulse.labels import LABEL_ORDER
from vitrapulse.model import BaselineCNN, ECGDataset
from vitrapulse.preprocess import build_dataset
from vitrapulse.train import step, validation_loss


def test_dataset_and_optimizer_step(tmp_path):
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    synthetic_release(raw)
    build_dataset(raw, processed, verify_release=False)
    dataset = ECGDataset(processed, "train")
    assert len(dataset) == 2
    x, y, mask, patients = next(
        iter(torch.utils.data.DataLoader(dataset, batch_size=2))
    )
    assert x.shape == (2, 12, 1000) and patients.tolist() == [1, 2]
    model = BaselineCNN()
    assert [
        layer.out_channels
        for layer in model.features
        if isinstance(layer, torch.nn.Conv1d)
    ] == [32, 64, 128, 128]
    assert sum(isinstance(layer, torch.nn.Linear) for layer in model.modules()) == 2
    batch_norms = [
        layer for layer in model.features if isinstance(layer, torch.nn.BatchNorm1d)
    ]
    assert len(batch_norms) == 4
    assert model(x[:1]).shape == (1, 7)
    assert mask.all()
    optimizer = torch.optim.Adam(model.parameters())
    before = model.head.weight.detach().clone()
    assert step(model, optimizer, x, y) > 0
    assert not torch.equal(before, model.head.weight)

    validation = ECGDataset(processed, "validation", require_complete_labels=True)
    loader = torch.utils.data.DataLoader(validation, batch_size=1)
    model.eval()
    signals, targets, _, _ = next(
        iter(torch.utils.data.DataLoader(validation, batch_size=len(validation)))
    )
    with torch.inference_mode():
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            model(signals), targets
        ).item()
    assert validation_loss(model, loader, "cpu") == pytest.approx(expected)


def predictions(split="validation"):
    y = np.zeros((4, 7), dtype=int)
    y[:, 0] = [0, 1, 0, 1]
    y[:, 1] = 1
    mask = np.ones_like(y)
    mask[:, 3:] = 0
    mask[2, 0] = 0
    scores = np.tile([0.4, 0.8, 0.6, 0.9, 0.9, 0.9, 0.9], (4, 1))
    scores[:, 0] = [0.1, 0.7, 0.99, 0.9]
    return Predictions(split, scores, y, mask, np.array([1, 1, 2, 3]))


def test_thresholds_support_and_undefined_metrics():
    data = predictions()
    thresholds, reasons = fit_thresholds(data)
    assert thresholds == [0.7, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    assert reasons[1:] == ["fallback_insufficient_classes"] * 6
    result = metrics(data, thresholds)
    assert result["per_target"]["NORM"] == {
        "support": 3,
        "positives": 2,
        "negatives": 1,
        "masked": 1,
        "auroc": 1.0,
        "average_precision": 1.0,
        "sensitivity": 1.0,
        "specificity": 1.0,
        "precision": 1.0,
    }
    assert result["macro"] == {
        "auroc": {"value": 1.0, "defined_labels": 1},
        "average_precision": {"value": 1.0, "defined_labels": 2},
    }
    assert result["per_target"]["MI"]["specificity"] is None
    assert result["per_target"]["ISCHEMIA"]["sensitivity"] is None
    assert result["per_target"]["STTC"]["precision"] is None
    data.scores[2, 0] = 0.0
    assert metrics(data, thresholds) == result
    assert fit_thresholds(data) == (thresholds, reasons)
    for split in ("train", "test"):
        with pytest.raises(ValueError, match="validation split"):
            fit_thresholds(predictions(split))


def test_bootstrap_keeps_patient_clusters(monkeypatch):
    observed = []
    data = predictions("test")
    real_metrics = evaluation.metrics

    def capture(sampled, thresholds):
        observed.append(sampled.patients.tolist())
        # Patient 1 contributes both ECGs for each time that patient is sampled.
        count = np.count_nonzero(sampled.patients == 1)
        assert count % 2 == 0
        assert count // 2 + np.count_nonzero(sampled.patients != 1) == 3
        return real_metrics(sampled, thresholds)

    monkeypatch.setattr(evaluation, "metrics", capture)
    report = bootstrap(data, [0.5] * 7, 12, 17)
    assert len(observed) == 12
    assert len(set(map(tuple, observed))) > 1
    assert report["patients"] == 3
    assert 0 < report["intervals"]["macro/auroc"]["defined_draws"] < 12
    assert report["intervals"]["macro/auroc"]["bounds"] == [1.0, 1.0]
    assert report["intervals"]["HYP/sensitivity"]["bounds"] is None


def test_bundle_roundtrip_and_incompatible_contract(tmp_path):
    path = tmp_path / "bundle.pt"
    rng = torch.Generator().manual_seed(17)
    signal = torch.randn(2, 12, 1000, generator=rng)
    model = BaselineCNN().eval()
    config = metadata([0.5] * 7, "synthetic", "revision")
    save_bundle(path, model, config)
    restored, loaded = load_bundle(path)
    assert loaded == config
    torch.testing.assert_close(
        restored(signal).sigmoid(), model(signal).sigmoid(), rtol=0, atol=1e-7
    )
    original = torch.load(path, weights_only=True)
    for key, changed, error in [
        ("architecture", "unknown-cnn", "Unsupported model architecture"),
        ("model_config", None, "Missing model settings"),
        ("label_order", list(reversed(LABEL_ORDER)), "label order"),
        ("preprocessing_version", "changed", "preprocessing"),
        ("thresholds", [float("nan")] * 7, "finite"),
    ]:
        torch.save(dict(original, metadata=dict(config, **{key: changed})), path)
        with pytest.raises(ValueError, match=error):
            load_bundle(path)
    fixture_bundle(path)
    fixture, cfg = load_bundle(path)
    assert (fixture(signal).sigmoid() >= torch.tensor(cfg["thresholds"])).sum(
        dim=1
    ).tolist() == [2, 2]


def test_private_kaggle_fixture_runs_the_shipped_script(tmp_path):
    root = Path(__file__).resolve().parents[1]
    staging = tmp_path / "job"
    for invalid in ("u/Bad ID", "job", "/", "user/../../job"):
        with pytest.raises(ValueError, match="job ID"):
            prepare(root, staging, invalid, 1)
    with pytest.raises(ValueError, match="positive"):
        prepare(root, staging, "testowner/fixture-job", 0)
    with pytest.raises(ValueError, match="must differ"):
        prepare(root, staging, PREPARED_SOURCE)
    assert not staging.exists()
    config = tmp_path / "experiment.toml"
    config.write_text(
        (root / "configs/baseline_cnn.toml")
        .read_text()
        .replace("channels = [32, 64, 128, 128]", "channels = [8, 16, 24, 32]")
        .replace("batch_norm = true", "batch_norm = false")
        .replace("classifier_dropout = 0.3", "classifier_dropout = 0.45")
    )
    launch = prepare(root, staging, "testowner/fixture-job", 3, config=config)
    meta = json.loads((staging / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["dataset_sources"] == []
    assert meta["kernel_sources"] == ["mmfarouk/vitrapulse-ptbxl-100hz-v2"]
    assert [cmd[1] for cmd in launch["commands"]] == ["vitrapulse.train"]
    assert set(p.name for p in staging.iterdir()) == {"run.py", "kernel-metadata.json"}
    config.unlink()  # The staged script contains its own copy.
    output = tmp_path / "output"
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("KAGGLE_")
    }
    subprocess.run(
        [sys.executable, staging / "run.py", "--fixture", "--output", output],
        cwd=tmp_path,
        env=env,
        check=True,
    )
    tracking = output / "tracking"
    assert {path.name for path in output.iterdir()} == {"bundle.pt", "tracking"}
    events = [
        json.loads(s) for s in (tracking / "train.jsonl").read_text().splitlines()
    ]
    restored, frozen = load_bundle(output / "bundle.pt")
    train_events = [r for r in events if r["logger"] == "vitrapulse.train"]
    assert train_events and all(
        r["correlation_id"] == r["mlflow_run_id"] == frozen["run_id"]
        for r in train_events
    )
    assert train_events[-1]["message"].startswith(
        f"Selected epoch {frozen['best_epoch']} "
    )
    assert frozen["code_revision"] == launch["code_revision"]
    assert frozen["model_config"]["channels"] == [8, 16, 24, 32]
    assert frozen["model_config"]["classifier_dropout"] == 0.45
    assert not any(
        isinstance(layer, torch.nn.BatchNorm1d) for layer in restored.modules()
    )
    client = MlflowClient(tracking_uri=f"sqlite:///{tracking / 'mlflow/tracking.db'}")
    report = json.loads(
        Path(
            client.download_artifacts(frozen["validation_run_id"], "validation.json")
        ).read_text()
    )
    assert json.loads((tracking / "validation.json").read_text()) == report
    assert (
        report["split"] == "validation" and frozen["thresholds"] == report["thresholds"]
    )
    validation_event = next(r for r in events if r["logger"] == "vitrapulse.evaluation")
    assert validation_event["mlflow_run_id"] == report["mlflow_run_id"]
    training = client.get_run(frozen["mlflow_run_id"])
    validation = client.get_run(report["mlflow_run_id"])
    assert training.info.status == validation.info.status == "FINISHED"
    assert training.data.metrics["bce"] > 0
    assert f"seed={training.data.params['seed']} " in train_events[0]["message"]
    assert training.data.params["device"] == "cpu"
    assert training.data.params["epochs"] == "3"
    assert frozen["selection_metric"] == "validation_bce"
    history = client.get_metric_history(
        training.info.run_id, frozen["selection_metric"]
    )
    assert sorted(metric.step for metric in history) == [1, 2, 3]
    winner = min(history, key=lambda metric: (metric.value, metric.step))
    assert frozen["best_epoch"] == winner.step
    assert frozen["best_validation_bce"] == winner.value
    assert training.data.params["model.classifier_dropout"] == "0.45"
    assert validation.data.tags["training_run_id"] == training.info.run_id
    assert validation.data.metrics["macro_auroc"] == report["macro"]["auroc"]["value"]
    assert {
        artifact.path for artifact in client.list_artifacts(validation.info.run_id)
    } == {
        "bundle.pt",
        "thresholds.json",
        "validation.json",
    }


def test_private_kaggle_preprocessing_job_keeps_dataset_as_output(tmp_path):
    root = Path(__file__).resolve().parents[1]
    staging = tmp_path / "job"
    launch = prepare(root, staging, "testowner/prepare-ptbxl", preprocess_only=True)
    assert launch["kernel"]["dataset_sources"] == ["prinintya/ptbxl-103"]
    assert launch["kernel"]["kernel_sources"] == []
    assert launch["commands"] == [
        [
            "-m",
            "vitrapulse.preprocess",
            "--dataset-root",
            "<mounted-release>",
            "--output-dir",
            "/kaggle/working/100hz-v2",
        ]
    ]
    output = tmp_path / "output"
    subprocess.run(
        [sys.executable, staging / "run.py", "--fixture", "--output", output],
        cwd=tmp_path,
        check=True,
    )
    dataset_dir = output / "100hz-v2"
    assert list(output.iterdir()) == [dataset_dir]
    assert {path.name for path in dataset_dir.iterdir()} == {
        "manifest.json",
        "index.jsonl",
        "signals.f32",
    }
    assert len(ECGDataset(dataset_dir, "train", require_complete_labels=True)) == 2


def test_kaggle_training_uses_mounted_prepared_dataset(tmp_path, monkeypatch, capsys):
    mount = tmp_path / "input"
    raw = mount / "raw"
    processed = mount / "prepared-job/100hz-v2"
    synthetic_release(raw)
    build_dataset(raw, processed, verify_release=False)
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vitrapulse.kaggle_runner",
            "--input-root",
            str(mount),
            "--output",
            str(output),
            "--code-revision",
            "test-revision",
        ],
    )
    process = MagicMock()
    process.return_value.__enter__.return_value.wait.return_value = 0
    monkeypatch.setattr(kaggle_runner.subprocess, "Popen", process)

    kaggle_runner.main()

    process.assert_called_once()
    command = process.call_args.args[0]
    assert command[1:5] == ["-m", "vitrapulse.train", "--dataset", str(processed)]
    assert command[command.index("--device") + 1] == "cuda"

    (processed / "signals.f32").unlink()
    with pytest.raises(SystemExit, match="2"):
        kaggle_runner.main()
    assert "Expected one prepared dataset" in capsys.readouterr().err
    process.assert_called_once()


def test_frozen_evaluation_on_synthetic_test_split(tmp_path):
    from vitrapulse.evaluation import held_out

    raw, processed = tmp_path / "raw", tmp_path / "processed"
    synthetic_release(raw)
    build_dataset(raw, processed, verify_release=False)
    dataset = ECGDataset(processed, "validation")
    bundle, report = tmp_path / "fixture.pt", tmp_path / "test.json"
    meta = metadata([0.5] * 7, dataset.dataset_version, "test")
    meta["mlflow_run_id"] = "frozen-training-run"
    save_bundle(bundle, BaselineCNN(), meta)
    held_out(processed, bundle, report, 8, 17)
    metrics = json.loads(report.read_text())
    assert metrics["split"] == "test" and metrics["patient_bootstrap"]["patients"] == 2
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow/tracking.db'}")
    run = client.get_run(metrics["mlflow_run_id"])
    assert run.data.tags["training_run_id"] == meta["mlflow_run_id"]
    assert [artifact.path for artifact in client.list_artifacts(run.info.run_id)] == [
        "test.json"
    ]
