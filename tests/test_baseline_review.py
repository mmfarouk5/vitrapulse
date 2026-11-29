import json
from pathlib import Path

import torch
from mlflow import MlflowClient

import vitrapulse.train as training
from vitrapulse.bundle import load_bundle
from vitrapulse.evaluation import fit_thresholds, predict
from vitrapulse.kaggle_runner import synthetic_release
from vitrapulse.model import ECGDataset
from vitrapulse.models import model_from_settings
from vitrapulse.preprocess import build_dataset


def test_baseline_training_and_validation(tmp_path, monkeypatch):
    raw, dataset = tmp_path / "raw", tmp_path / "data"
    synthetic_release(raw)
    build_dataset(raw, dataset, verify_release=False)
    run = tmp_path / "baseline"
    losses = iter([0.5, 0.4, 0.4, 0.6])
    epoch_weights = []

    def validation_loss(model, loader, device):
        epoch_weights.append(
            {name: tensor.clone() for name, tensor in model.state_dict().items()}
        )
        return next(losses)

    monkeypatch.setattr(training, "validation_loss", validation_loss)
    bundle = training.train(
        dataset,
        run,
        epochs=4,
        seed=17,
        batch_size=32,
        learning_rate=0.001,
        device="cpu",
        code_revision="fixture",
    )
    assert list(run.iterdir()) == [bundle]
    model, frozen = load_bundle(bundle)
    assert frozen["best_epoch"] == 2
    assert frozen["best_validation_masked_bce"] == 0.4
    assert not torch.equal(
        epoch_weights[1]["head.weight"], epoch_weights[3]["head.weight"]
    )
    torch.testing.assert_close(model.state_dict(), epoch_weights[1], rtol=0, atol=0)
    reference = model_from_settings(frozen).eval()
    reference.load_state_dict(epoch_weights[1])
    validation = ECGDataset(dataset, "validation")
    signal = validation[0][0].unsqueeze(0)
    with torch.inference_mode():
        torch.testing.assert_close(model(signal).sigmoid(), reference(signal).sigmoid())
    thresholds, _ = fit_thresholds(predict(reference, validation))
    assert frozen["thresholds"] == thresholds

    client = MlflowClient(
        tracking_uri=f"sqlite:///{tmp_path / 'baseline-tracking/mlflow/tracking.db'}"
    )
    report = json.loads(
        Path(
            client.download_artifacts(frozen["validation_run_id"], "validation.json")
        ).read_text()
    )

    assert report["split"] == "validation"
    assert all(target["support"] == 2 for target in report["per_target"].values())
    assert report["per_target"]["MI"]["positives"] == 1
    assert report["per_target"]["BBB"]["auroc"] is None
    assert frozen["thresholds"] == report["thresholds"]
