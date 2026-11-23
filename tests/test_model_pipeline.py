import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from vitrapulse import evaluation
from vitrapulse.bundle import fixture_bundle, load_bundle, metadata, save_bundle
from vitrapulse.evaluation import Predictions, bootstrap, fit_thresholds, metrics
from vitrapulse.kaggle import prepare
from vitrapulse.kaggle_runner import synthetic_release
from vitrapulse.labels import LABEL_ORDER
from vitrapulse.model import BaselineCNN, ECGDataset
from vitrapulse.preprocess import build_dataset
from vitrapulse.train import masked_loss, step


def test_t05_dataset_and_masked_optimizer_step(tmp_path):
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
    ] == [32, 64, 128]
    preds = model(x)
    assert preds.shape == (2, 7)
    mask[:, 2:] = False
    changed = y.clone()
    changed[~mask] = 1 - changed[~mask]
    loss = masked_loss(preds, y, mask)
    np.testing.assert_allclose(
        float(loss.detach()),
        torch.nn.functional.binary_cross_entropy_with_logits(
            preds[:, :2], y[:, :2]
        ).item(),
    )
    loss2 = masked_loss(preds, changed, mask)
    torch.testing.assert_close(loss, loss2)
    grads = torch.autograd.grad(loss, preds, retain_graph=True)[0]
    torch.testing.assert_close(grads, torch.autograd.grad(loss2, preds)[0])
    assert not grads[~mask].any()
    optimizer = torch.optim.Adam(model.parameters())
    before = model.head.weight.detach().clone()
    assert step(model, optimizer, x, y, mask) > 0
    assert not torch.equal(before, model.head.weight)
    after = model.head.weight.detach().clone()
    updates = optimizer.state[model.head.weight]["step"].clone()
    assert step(model, optimizer, x, y, torch.zeros_like(mask)) is None
    torch.testing.assert_close(after, model.head.weight)
    torch.testing.assert_close(updates, optimizer.state[model.head.weight]["step"])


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
    assert not staging.exists()
    launch = prepare(root, staging, "testowner/fixture-job", 1)
    meta = json.loads((staging / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["dataset_sources"] == ["prinintya/ptbxl-103"]
    assert [cmd[1] for cmd in launch["commands"]] == [
        "vitrapulse.preprocess",
        "vitrapulse.train",
        "vitrapulse.evaluation",
    ]
    assert set(p.name for p in staging.iterdir()) == {"run.py", "kernel-metadata.json"}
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
    settings = json.loads((output / "settings.json").read_text())
    events = [json.loads(s) for s in (output / "train.jsonl").read_text().splitlines()]
    assert settings["device"] == "cpu"
    train_events = [r for r in events if r["logger"] == "vitrapulse.train"]
    assert train_events and all(
        r["correlation_id"] == settings["run_id"] for r in train_events
    )
    assert (
        "seed=17" in train_events[0]["message"]
        and "masked_bce=" in train_events[-1]["message"]
    )
    _, frozen = load_bundle(output / "bundle.pt")
    assert frozen["code_revision"] == launch["code_revision"]
    report = json.loads((output / "validation.json").read_text())
    assert (
        report["split"] == "validation" and frozen["thresholds"] == report["thresholds"]
    )
    assert not (output / "test.json").exists()


def test_frozen_evaluation_on_synthetic_test_split(tmp_path):
    from vitrapulse.evaluation import held_out

    raw, processed = tmp_path / "raw", tmp_path / "processed"
    synthetic_release(raw)
    build_dataset(raw, processed, verify_release=False)
    dataset = ECGDataset(processed, "validation")
    bundle, report = tmp_path / "fixture.pt", tmp_path / "test.json"
    save_bundle(
        bundle, BaselineCNN(), metadata([0.5] * 7, dataset.dataset_version, "test")
    )
    held_out(processed, bundle, report, 8, 17)
    metrics = json.loads(report.read_text())
    assert metrics["split"] == "test" and metrics["patient_bootstrap"]["patients"] == 2
