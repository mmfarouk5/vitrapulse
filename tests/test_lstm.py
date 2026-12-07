import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from vitrapulse.bundle import load_bundle, metadata, save_bundle
from vitrapulse.devices import prepare_upload
from vitrapulse.experiment import load_experiment
from vitrapulse.explanations import evaluate_explanation, explain
from vitrapulse.kaggle import PREPARED_SOURCE, prepare
from vitrapulse.models import build_model
from vitrapulse.models.lstm import BaselineLSTM
from vitrapulse.signals import LEAD_ORDER, Lead

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "bidirectional": (ROOT / "configs/lstm_bidirectional.toml", True, 147_975),
    "unidirectional": (ROOT / "configs/lstm_unidirectional.toml", False, 57_863),
}


@pytest.mark.parametrize("variant", ["bidirectional", "unidirectional"])
def test_lstm_configs_build_expected_architecture_and_params(variant):
    path, expected_bidirectional, expected_params = CONFIGS[variant]
    experiment = load_experiment(path)
    model = build_model(experiment.architecture, experiment.model).eval()
    assert isinstance(model, BaselineLSTM)
    assert model.lstm.bidirectional is expected_bidirectional
    assert model.lstm.input_size == 12
    assert model.lstm.hidden_size == 64
    assert model.lstm.num_layers == 2
    assert sum(p.numel() for p in model.parameters()) == expected_params
    x = torch.randn(2, 12, 1000)
    assert model(x).shape == (2, 7)


def test_unidirectional_lstm_is_causal_while_bidirectional_uses_future():
    uni_exp = load_experiment(CONFIGS["unidirectional"][0])
    bi_exp = load_experiment(CONFIGS["bidirectional"][0])
    uni = build_model(uni_exp.architecture, uni_exp.model).eval()
    bi = build_model(bi_exp.architecture, bi_exp.model).eval()

    rng = torch.Generator().manual_seed(42)
    base = torch.randn(1, 12, 1000, generator=rng)
    perturbed = base.clone()
    perturbed[:, :, 500:] += 2.0

    with torch.inference_mode():
        uni_a, _ = uni.lstm(base.transpose(1, 2))
        uni_b, _ = uni.lstm(perturbed.transpose(1, 2))
        assert torch.equal(uni_a[:, :500, :], uni_b[:, :500, :])
        assert not torch.equal(uni_a[:, 500:, :], uni_b[:, 500:, :])

        bi_a, _ = bi.lstm(base.transpose(1, 2))
        bi_b, _ = bi.lstm(perturbed.transpose(1, 2))
        assert not torch.equal(bi_a[:, :500, :], bi_b[:, :500, :])


def test_lstm_validation_errors_and_single_layer_dropout():
    with pytest.raises(ValueError, match="hidden_size"):
        BaselineLSTM(hidden_size=0)
    with pytest.raises(ValueError, match="num_layers"):
        BaselineLSTM(num_layers=0)
    with pytest.raises(ValueError, match="bidirectional"):
        BaselineLSTM(bidirectional="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="classifier width"):
        BaselineLSTM(hidden_features=0)
    with pytest.raises(ValueError, match="Dropout"):
        BaselineLSTM(lstm_dropout=1.0)
    with pytest.raises(ValueError, match="Dropout"):
        BaselineLSTM(classifier_dropout=-0.1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        single_layer = BaselineLSTM(num_layers=1, lstm_dropout=0.2).eval()
    assert not caught
    assert single_layer.lstm.dropout == 0.0
    assert single_layer(torch.randn(1, 12, 1000)).shape == (1, 7)

    with pytest.raises(ValueError, match=r"\[batch, 12, 1000\]"):
        single_layer(torch.randn(1, 12, 500))


@pytest.mark.parametrize("variant", ["bidirectional", "unidirectional"])
def test_bundle_roundtrip_and_integrated_gradients(tmp_path, variant):
    config_path, _, _ = CONFIGS[variant]
    experiment = load_experiment(config_path)
    model = build_model(experiment.architecture, experiment.model).eval()
    bundle_path = tmp_path / f"{variant}.pt"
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


@pytest.mark.parametrize("variant", ["bidirectional", "unidirectional"])
def test_kaggle_staging_and_fixture_smoke(tmp_path, variant):
    config_path, _, _ = CONFIGS[variant]
    staging = tmp_path / f"job-{variant}"
    launch = prepare(
        ROOT,
        staging,
        f"testowner/lstm-{variant}",
        epochs=2,
        config=config_path,
    )
    meta = json.loads((staging / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["kernel_sources"] == [PREPARED_SOURCE]
    assert launch["kernel"]["dataset_sources"] == []

    output = tmp_path / f"output-{variant}"
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("KAGGLE_")
    }
    subprocess.run(
        [sys.executable, staging / "run.py", "--fixture", "--output", output],
        cwd=tmp_path,
        env=env,
        check=True,
    )
    restored, frozen = load_bundle(output / "bundle.pt")
    assert isinstance(restored, BaselineLSTM)
    assert frozen["architecture"] == BaselineLSTM.architecture
    assert frozen["model_config"] == load_experiment(config_path).model
    assert (output / "tracking/validation.json").is_file()
