import json

import pytest

from vitrapulse.compare_runs import compare
from vitrapulse.evaluation import validate
from vitrapulse.kaggle_runner import synthetic_release
from vitrapulse.preprocess import build_dataset
from vitrapulse.train import train
from vitrapulse.validation_review import review_packet


def test_validation_review_and_controlled_comparison(tmp_path):
    raw, dataset = tmp_path / "raw", tmp_path / "data"
    synthetic_release(raw)
    build_dataset(raw, dataset, verify_release=False)
    runs = [tmp_path / "baseline", tmp_path / "experiment"]
    for epochs, run in enumerate(runs, 1):
        checkpoint = train(
            dataset,
            run,
            epochs=epochs,
            seed=17,
            batch_size=32,
            learning_rate=0.001,
            device="cpu",
            code_revision="fixture",
        )
        validate(dataset, checkpoint, run)
    packet = review_packet(dataset, runs[0] / "bundle.pt")
    assert packet["split"] == "validation"
    assert {e["ecg_id"] for row in packet["cases"] for e in row["examples"]} == {3, 4}
    for row in packet["counts"]:
        assert sum(row[k] for k in ("tp", "fp", "tn", "fn")) == 2
    table = compare(*runs)
    assert "| Macro | average_precision" in table
    assert "| MI | sensitivity" in table
    assert "undefined" in table
    settings = runs[1] / "settings.json"
    settings.write_text(json.dumps(dict(json.loads(settings.read_text()), seed=10)))
    with pytest.raises(ValueError, match="matched runs"):
        compare(*runs)
