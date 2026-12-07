import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from mlflow import MlflowClient
from torch import nn

from vitrapulse.bundle import load_bundle, metadata, save_bundle
from vitrapulse.devices import prepare_upload
from vitrapulse.experiment import load_experiment
from vitrapulse.explanations import evaluate_explanation, explain
from vitrapulse.kaggle import PREPARED_SOURCE, prepare
from vitrapulse.kaggle_runner import synthetic_release
from vitrapulse.models import build_model
from vitrapulse.models.per_lead_cnn_lstm import PerLeadCNNLSTM
from vitrapulse.preprocess import build_dataset
from vitrapulse.signals import LEAD_ORDER, Lead
from vitrapulse.train import step, train

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/per_lead_cnn_mid_lstm.toml"


def test_per_lead_cnn_lstm_config_and_stages():
    experiment = load_experiment(CONFIG)
    assert experiment.training["grad_clip"] == 1.0

    model = build_model(experiment.architecture, experiment.model).eval()
    assert isinstance(model, PerLeadCNNLSTM)
    branch_convs = [m for m in model.branches if isinstance(m, nn.Conv1d)]
    joint_convs = [m for m in model.joint if isinstance(m, nn.Conv1d)]
    assert len(branch_convs) == 2 and all(conv.groups == 12 for conv in branch_convs)
    assert len(joint_convs) == 2 and all(conv.groups == 1 for conv in joint_convs)
    assert model.lstm.input_size == 96
    assert model.lstm.hidden_size == 64
    assert model.lstm.num_layers == 2
    assert model.lstm.bidirectional is True
    assert sum(p.numel() for p in model.parameters()) == 279_783

    x = torch.randn(2, 12, 1000)
    assert model(x).shape == (2, 7)


def test_per_lead_cnn_lstm_validation_and_grad_clip_config(tmp_path):
    bad_clip = tmp_path / "bad_clip.toml"
    bad_clip.write_text(
        CONFIG.read_text().replace("grad_clip = 1.0", "grad_clip = 0.0")
    )
    with pytest.raises(ValueError, match="grad_clip"):
        load_experiment(bad_clip)

    with pytest.raises(ValueError, match="branch_channels must be nonempty"):
        PerLeadCNNLSTM(branch_channels=[])
    with pytest.raises(ValueError, match="hidden_size"):
        PerLeadCNNLSTM(lstm_hidden=0)
    model = PerLeadCNNLSTM().eval()
    with pytest.raises(ValueError, match=r"\[batch, 12, 1000\]"):
        model(torch.randn(1, 12, 500))


def test_step_clips_gradient_norm():
    model = PerLeadCNNLSTM()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.randn(2, 12, 1000) * 50.0
    targets = torch.ones(2, 7)
    loss = step(model, optimizer, x, targets, grad_clip=0.25)
    assert np.isfinite(loss)
    total_norm = torch.sqrt(
        sum(p.grad.pow(2).sum() for p in model.parameters() if p.grad is not None)
    )
    assert total_norm.item() <= 0.25 + 1e-5


def test_bundle_roundtrip_and_integrated_gradients(tmp_path):
    experiment = load_experiment(CONFIG)
    model = build_model(experiment.architecture, experiment.model).eval()
    bundle_path = tmp_path / "bundle.pt"
    meta = metadata([0.5] * 7, "synthetic", "test-rev", model=model)
    save_bundle(bundle_path, model, meta)
    restored, loaded = load_bundle(bundle_path)
    assert loaded == meta

    signal = torch.randn(2, 12, 1000)
    with torch.inference_mode():
        torch.testing.assert_close(
            restored(signal).sigmoid(), model(signal).sigmoid(), rtol=0, atol=1e-7
        )

    times = np.arange(1000) / 100.0
    waveform = 0.2 * np.sin(2 * np.pi * times)
    prepared = prepare_upload(
        tuple(Lead(name, waveform.copy(), 100, "mV") for name in LEAD_ORDER)
    )
    explanation = explain(restored, prepared, 0)
    assert len(explanation["overlay"]) == 12
    assert all(
        len(lead["values"]) == 1000 and np.isfinite(lead["values"]).all()
        for lead in explanation["overlay"]
    )
    check = evaluate_explanation(restored, prepared, 0)
    assert check["target"] == "NORM"


def test_train_logs_grad_clip_and_kaggle_fixture_smoke(tmp_path):
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    synthetic_release(raw)
    build_dataset(raw, processed, verify_release=False)

    experiment = load_experiment(CONFIG)
    out = tmp_path / "run"
    bundle = train(
        processed,
        out,
        code_revision="test-rev",
        epochs=2,
        seed=42,
        batch_size=2,
        learning_rate=0.001,
        weight_decay=0.0001,
        grad_clip=1.0,
        architecture=experiment.architecture,
        model_config=experiment.model,
    )
    restored, frozen = load_bundle(bundle)
    assert isinstance(restored, PerLeadCNNLSTM)
    assert "signal_transform" not in frozen
    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'run-tracking/mlflow/tracking.db'}"
    )
    training_run = client.get_run(frozen["mlflow_run_id"])
    assert training_run.data.params["grad_clip"] == "1.0"

    staging = tmp_path / "job"
    launch = prepare(
        ROOT,
        staging,
        "testowner/per-lead-mid-lstm",
        epochs=2,
        config=CONFIG,
    )
    meta = json.loads((staging / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["kernel_sources"] == [PREPARED_SOURCE]
    assert launch["kernel"]["dataset_sources"] == []

    fixture_out = tmp_path / "fixture-out"
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("KAGGLE_")
    }
    subprocess.run(
        [sys.executable, staging / "run.py", "--fixture", "--output", fixture_out],
        cwd=tmp_path,
        env=env,
        check=True,
    )
    staged_model, staged_frozen = load_bundle(fixture_out / "bundle.pt")
    assert isinstance(staged_model, PerLeadCNNLSTM)
    assert staged_frozen["architecture"] == PerLeadCNNLSTM.architecture
    assert staged_frozen["model_config"] == experiment.model
    assert (fixture_out / "tracking/validation.json").is_file()
