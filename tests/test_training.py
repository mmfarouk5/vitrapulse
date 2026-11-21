import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vitrapulse.data.cache import load_cache, materialize
from vitrapulse.data.preprocessing import PreprocessedDataset
from vitrapulse.data.signals import Normalization
from vitrapulse.kaggle import main as kaggle_main
from vitrapulse.kaggle import stage_kernel
from vitrapulse.model import EcgCnn, masked_bce
from vitrapulse.training import ModelInputs, training_data


def test_cnn_and_masked_loss_without_fitting() -> None:
    cnn = EcgCnn().eval()
    with torch.inference_mode():
        assert cnn(torch.zeros((2, 12, 1000))).shape == (2, 7)
        assert cnn(torch.zeros((2, 12, 5000))).shape == (2, 7)
    logits = torch.zeros((1, 7), requires_grad=True)
    mask = torch.tensor([[True, False, True, False, False, False, True]])
    targets = torch.zeros((1, 7))
    altered = targets.masked_fill(~mask, float("nan"))
    torch.testing.assert_close(
        masked_bce(logits, targets, mask), masked_bce(logits, altered, mask)
    )
    torch.testing.assert_close(
        masked_bce(logits, altered, torch.zeros_like(mask)), torch.tensor(0.0)
    )


def test_cache_reuse_train_only_preprocessing_and_corruption(tmp_path: Path) -> None:
    fit = Normalization((1.0,) * 12, (2.0,) * 12, (2.0,) * 12)
    dataset = PreprocessedDataset(
        data_dir=tmp_path / "raw",
        entries={
            i: {
                "patient_id": i,
                "ecg_id": i,
                "strat_fold": fold,
                "scp_codes": {},
                "waveforms": {},
            }
            for i, fold in ((1, 1), (2, 9), (3, 10))
        },
        splits={1: "train", 2: "validation", 3: "test"},
        targets={
            i: {
                "ecg_id": i,
                "values": [1, 0, 0, 0, 0, 0, 0],
                "mask": [True] * 7,
                "ignored_non_diagnostic_codes": [],
                "unknown_likelihood_codes": [],
                "norm_conflict": False,
                "exclusion_reason": None,
            }
            for i in range(1, 4)
        },
        quality={},
        normalization={"100": {"raw": fit}},
        manifest_sha256="c" * 64,
    )
    directory = tmp_path / "processed"
    with patch.object(
        dataset, "waveform", side_effect=lambda ecg, *_: np.full((12, 1000), ecg * 3.0)
    ) as waveform:
        digest = materialize(
            dataset,
            directory,
            rate=100,
            variant="raw",
            import_sha256="a" * 64,
            target_manifest_sha256="b" * 64,
        )
        assert (
            materialize(
                dataset,
                directory,
                rate=100,
                variant="raw",
                import_sha256="a" * 64,
                target_manifest_sha256="b" * 64,
            )
            == digest
        )
        assert waveform.call_count == 3
    cache = load_cache(directory)
    train, validation = training_data(cache)
    torch.testing.assert_close(
        ModelInputs(train, cache.normalization)[0][0], torch.ones((12, 1000))
    )
    torch.testing.assert_close(
        ModelInputs(validation, cache.normalization)[0][0], torch.full((12, 1000), 2.5)
    )
    (directory / "test-signals.npy").write_bytes(b"damaged")
    training_data(cache)
    with pytest.raises(ValueError, match="checksum"):
        cache.split("test")


def test_stage_kernel_is_private_and_does_not_submit(tmp_path: Path) -> None:
    with patch(
        "vitrapulse.kaggle.subprocess.check_output", side_effect=["a" * 40, b"archive"]
    ) as source:
        stage_kernel(
            Path.cwd(), tmp_path, kernel="owner/vp-data-v1", stage="preprocess"
        )
    archive_args = source.call_args.args[0]
    assert archive_args[:3] == ["git", "archive", "--format=tar.gz"]
    assert archive_args[-4:] == ["src", "pyproject.toml", "uv.lock", ".python-version"]
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert metadata["is_private"] is True
    assert metadata["enable_gpu"] is True
    assert metadata["machine_shape"] == "NvidiaTeslaT4"
    assert metadata["dataset_sources"] == ["prinintya/ptbxl-103"]
    entry = (tmp_path / "entry.py").read_text()
    assert '["python", "install", "--install-dir", str(managed_dir),' in entry
    assert 'managed_dir.glob("*/bin/python3")' in entry
    assert '"python", "find"' not in entry
    assert '["sync", "--python", str(python),' in entry
    assert "base.resolve() != python" in entry
    assert 'run([str(bin_dir / "vitrapulse-cache"),' in entry
    compile(entry, "entry.py", "exec")


def test_preprocessing_submission_requests_t4(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vitrapulse-kaggle",
            "submit",
            "preprocess",
            "--kernel",
            "owner/vp-data-v1",
            "--directory",
            str(tmp_path),
        ],
    )
    with (
        patch(
            "vitrapulse.kaggle.subprocess.check_output",
            side_effect=["a" * 40, b"archive"],
        ),
        patch("vitrapulse.kaggle.cli") as cli,
    ):
        kaggle_main()
    cli.assert_called_once_with(
        ["kernels", "push", "-p", str(tmp_path), "--accelerator", "NvidiaTeslaT4"]
    )


def test_kaggle_requires_an_explicit_launch_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vitrapulse-kaggle",
            "submit",
            "train",
            "--kernel",
            "owner/test",
            "--directory",
            str(tmp_path),
        ],
    )
    with patch("vitrapulse.kaggle.cli") as cli, pytest.raises(SystemExit, match="2"):
        kaggle_main()
    cli.assert_not_called()


def test_mlflow_records_failed_run_without_fitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mlflow

    from vitrapulse.data.cache import Cache
    from vitrapulse.training import TrainingSettings, train

    monkeypatch.chdir(tmp_path)
    fit = Normalization((0.0,) * 12, (1.0,) * 12, (1.0,) * 12)
    cache = Cache(
        tmp_path / "cache", 100, "raw", fit, "a" * 64, "b" * 64, "c" * 64, "d" * 64, {}
    )
    lock = tmp_path / "uv.lock"
    lock.write_text("fixture lock")
    output = tmp_path / "artifacts" / "runs"
    tracking = f"sqlite:///{output.parent / 'mlflow.db'}"
    previous = mlflow.get_tracking_uri()
    try:
        with (
            patch(
                "vitrapulse.training.training_data",
                side_effect=ValueError("simulated rejected data"),
            ),
            pytest.raises(ValueError, match="simulated rejected data"),
        ):
            train(
                cache,
                output,
                TrainingSettings(device="cpu"),
                commit="a" * 40,
                lock=lock,
                label_approval="synthetic test",
                tracking_uri=tracking,
            )
        client = mlflow.MlflowClient(tracking_uri=tracking)
        experiment = client.get_experiment_by_name("vitrapulse-ecg")
        assert experiment is not None
        [run] = client.search_runs([experiment.experiment_id])
        assert run.info.status == "FAILED"
        assert run.data.params["cache_sha256"] == cache.manifest_sha256
    finally:
        mlflow.set_tracking_uri(previous)
