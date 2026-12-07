import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from vitrapulse.bundle import load_bundle, metadata, save_bundle
from vitrapulse.devices import prepare_upload
from vitrapulse.experiment import load_experiment
from vitrapulse.explanations import explain
from vitrapulse.kaggle import PREPARED_SOURCE, prepare
from vitrapulse.models import build_model
from vitrapulse.models.per_lead_cnn import PerLeadCNN
from vitrapulse.signals import LEAD_ORDER, Lead

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "late": (ROOT / "configs/per_lead_cnn_late.toml", 87_399, (4, 0)),
    "mid": (ROOT / "configs/per_lead_cnn_mid.toml", 95_463, (2, 2)),
}


@pytest.mark.parametrize("variant", ["late", "mid"])
def test_per_lead_configs_build_expected_architecture_and_params(variant):
    path, expected_params, (branch_blocks, joint_blocks) = CONFIGS[variant]
    experiment = load_experiment(path)
    model = build_model(experiment.architecture, experiment.model).eval()
    assert isinstance(model, PerLeadCNN)
    branch_convs = [m for m in model.branches if isinstance(m, nn.Conv1d)]
    joint_convs = [m for m in model.joint if isinstance(m, nn.Conv1d)]
    assert len(branch_convs) == branch_blocks
    assert len(joint_convs) == joint_blocks
    assert all(conv.groups == 12 for conv in branch_convs)
    assert all(conv.groups == 1 for conv in joint_convs)
    assert sum(p.numel() for p in model.parameters()) == expected_params
    x = torch.randn(2, 12, 1000)
    assert model(x).shape == (2, 7)


def test_per_lead_branches_isolate_leads_until_fusion():
    late_exp = load_experiment(CONFIGS["late"][0])
    late = build_model(late_exp.architecture, late_exp.model).eval()
    mid_exp = load_experiment(CONFIGS["mid"][0])
    mid = build_model(mid_exp.architecture, mid_exp.model).eval()

    rng = torch.Generator().manual_seed(42)
    base = torch.randn(1, 12, 1000, generator=rng)
    perturbed = base.clone()
    target_lead = 3
    perturbed[:, target_lead, :] += 1.5

    with torch.inference_mode():
        out_a = late.branches(base)
        out_b = late.branches(perturbed)
        width = late.model_config["branch_channels"][-1]
        for lead_index in range(12):
            lead_slice = slice(lead_index * width, (lead_index + 1) * width)
            if lead_index == target_lead:
                assert not torch.equal(out_a[:, lead_slice], out_b[:, lead_slice])
            else:
                assert torch.equal(out_a[:, lead_slice], out_b[:, lead_slice])

        # Mid-fusion joint convs mix across leads in time before pooling.
        joint_a = mid.joint(mid.branches(base))
        joint_b = mid.joint(mid.branches(perturbed))
        assert not torch.equal(joint_a, joint_b)


def test_per_lead_validation_errors():
    with pytest.raises(ValueError, match="branch_channels must be nonempty"):
        PerLeadCNN(branch_channels=[])
    with pytest.raises(ValueError, match="at most 9 total blocks"):
        PerLeadCNN(branch_channels=[4] * 5, joint_channels=[32] * 5)
    with pytest.raises(ValueError, match="odd kernel size"):
        PerLeadCNN(kernel_size=4)
    model = PerLeadCNN().eval()
    with pytest.raises(ValueError, match=r"\[batch, 12, 1000\]"):
        model(torch.randn(1, 12, 500))


@pytest.mark.parametrize("variant", ["late", "mid"])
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


@pytest.mark.parametrize("variant", ["late", "mid"])
def test_kaggle_staging_and_fixture_smoke(tmp_path, variant):
    config_path, _, _ = CONFIGS[variant]
    staging = tmp_path / f"job-{variant}"
    launch = prepare(
        ROOT,
        staging,
        f"testowner/per-lead-{variant}",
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
    assert isinstance(restored, PerLeadCNN)
    assert frozen["architecture"] == PerLeadCNN.architecture
    assert frozen["model_config"] == load_experiment(config_path).model
    assert (output / "tracking/validation.json").is_file()
