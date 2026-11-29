import json

from vitrapulse.bundle import load_bundle
from vitrapulse.evaluation import validate
from vitrapulse.kaggle_runner import synthetic_release
from vitrapulse.preprocess import build_dataset
from vitrapulse.train import train


def test_baseline_training_and_validation(tmp_path):
    raw, dataset = tmp_path / "raw", tmp_path / "data"
    synthetic_release(raw)
    build_dataset(raw, dataset, verify_release=False)
    run = tmp_path / "baseline"
    checkpoint = train(
        dataset,
        run,
        epochs=1,
        seed=17,
        batch_size=32,
        learning_rate=0.001,
        device="cpu",
        code_revision="fixture",
    )
    report = validate(dataset, checkpoint, run)

    assert report["split"] == "validation"
    assert all(target["support"] == 2 for target in report["per_target"].values())
    assert report["per_target"]["MI"]["positives"] == 1
    assert report["per_target"]["BBB"]["auroc"] is None
    _, frozen = load_bundle(run / "bundle.pt")
    settings = json.loads((run / "settings.json").read_text())
    assert frozen["run_id"] == settings["run_id"]
    assert frozen["thresholds"] == report["thresholds"]
