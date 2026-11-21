"""Manually start a tracked ECG research experiment."""

import json
import random
import re
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import mlflow
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from vitrapulse.data.cache import Cache, CachedSplit, load_cache
from vitrapulse.data.ptbxl import sha256_file
from vitrapulse.data.signals import Normalization
from vitrapulse.labels.mapping import LABEL_ORDER, MAPPING_VERSION
from vitrapulse.logging import Progress, configure_logging, operation
from vitrapulse.model import EcgCnn, masked_bce


@dataclass(frozen=True)
class TrainingSettings:
    seed: int = 17
    epochs: int = 10
    batch_size: int = 64
    learning_rate: float = 1e-3
    device: str = "cuda"

    def __post_init__(self) -> None:
        if (
            self.seed < 0
            or self.epochs < 1
            or self.batch_size < 1
            or not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0
            or self.device not in {"cpu", "cuda"}
        ):
            raise ValueError("Invalid training settings")


class ModelInputs(Dataset[tuple[Tensor, Tensor, Tensor]]):
    def __init__(self, split: CachedSplit, fit: Normalization) -> None:
        self.split = split
        self.fit = fit

    def __len__(self) -> int:
        return len(self.split.signals)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        signal = self.split.signals[index].astype(np.float64)
        return (
            torch.from_numpy(self.fit.apply(signal).astype(np.float32)),
            torch.tensor(self.split.targets[index], dtype=torch.float32),
            torch.tensor(self.split.mask[index], dtype=torch.bool),
        )


def training_data(cache: Cache) -> tuple[CachedSplit, CachedSplit]:
    train, validation = cache.split("train"), cache.split("validation")
    if (
        not len(train.ecg_ids)
        or not len(validation.ecg_ids)
        or np.intersect1d(train.patient_ids, validation.patient_ids).size
        or np.intersect1d(train.ecg_ids, validation.ecg_ids).size
    ):
        raise ValueError("Training and validation need nonempty, disjoint cohorts")
    return train, validation


@operation("training.fit")
def train(
    cache: Cache,
    output: Path,
    settings: TrainingSettings,
    *,
    commit: str,
    lock: Path,
    label_approval: str,
    tracking_uri: str,
    comparison: bool = False,
) -> str:
    if not label_approval.strip() or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(
            "Record a label approval and the full Git commit before training"
        )
    if not comparison and (cache.rate != 100 or cache.variant != "raw"):
        raise ValueError("The first baseline uses raw 100 Hz input")
    if settings.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but is unavailable")

    output.mkdir(parents=True, exist_ok=True)
    random.seed(settings.seed)
    np.random.seed(settings.seed % (2**32))
    torch.manual_seed(settings.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(settings.device)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("vitrapulse-ecg")
    with mlflow.start_run() as run:
        run_id = str(run.info.run_id)
        provenance = {
            **asdict(settings),
            "commit": commit,
            "cache_sha256": cache.manifest_sha256,
            "import_sha256": cache.import_sha256,
            "targets_sha256": cache.target_manifest_sha256,
            "preprocessing_sha256": cache.preprocessing_sha256,
            "rate": cache.rate,
            "variant": cache.variant,
            "label_mapping": MAPPING_VERSION,
            "label_approval": label_approval,
            "lock_sha256": sha256_file(lock),
            "experiment_type": "comparison" if comparison else "baseline",
        }
        mlflow.log_params(provenance)
        mlflow.log_artifact(str(lock))
        mlflow.log_dict(
            {k: v for k, v in cache.file_hashes.items() if not k.startswith("test-")},
            "split-checksums.json",
        )
        mlflow.log_dict(asdict(cache.normalization), "normalization.json")
        train_split, validation_split = training_data(cache)
        generator = torch.Generator().manual_seed(settings.seed)
        loader = DataLoader(
            ModelInputs(train_split, cache.normalization),
            batch_size=settings.batch_size,
            shuffle=True,
            generator=generator,
        )
        validation_loader = DataLoader(
            ModelInputs(validation_split, cache.normalization),
            batch_size=settings.batch_size,
        )
        model = EcgCnn().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
        batches_per_epoch = len(loader)
        batches = Progress("training.batch", settings.epochs * batches_per_epoch)
        epochs = Progress("training.epoch", settings.epochs, interval_seconds=0)
        for epoch in range(settings.epochs):
            model.train()
            for batch, (waves, targets, mask) in enumerate(loader, start=1):
                mask = mask.to(device)
                if mask.any():
                    optimizer.zero_grad()
                    loss = masked_bce(model(waves.to(device)), targets.to(device), mask)
                    torch.autograd.backward(loss)
                    optimizer.step()
                batches.update(epoch * batches_per_epoch + batch)
            model.eval()
            numerator, denominator = 0.0, 0
            with torch.inference_mode():
                for waves, targets, mask in validation_loader:
                    known = int(mask.sum())
                    numerator += (
                        float(
                            masked_bce(
                                model(waves.to(device)),
                                targets.to(device),
                                mask.to(device),
                            )
                        )
                        * known
                    )
                    denominator += known
            if not denominator:
                raise ValueError("Validation has no known labels")
            validation_loss = numerator / denominator
            mlflow.log_metric("validation_masked_bce", validation_loss, step=epoch + 1)
            epochs.update(epoch + 1)
        result = {
            "run_id": run_id,
            "validation_masked_bce": validation_loss,
            "validation_known_labels": denominator,
        }
        destination = output / run_id
        with TemporaryDirectory(dir=output) as work:
            stage = Path(work) / "run"
            stage.mkdir()
            torch.save(model.state_dict(), stage / "checkpoint.pt")
            (stage / "validation.json").write_text(json.dumps(result) + "\n")
            (stage / "run.json").write_text(
                json.dumps(
                    {
                        **provenance,
                        "run_id": run_id,
                        "class_order": LABEL_ORDER,
                        "checkpoint_sha256": sha256_file(stage / "checkpoint.pt"),
                    }
                )
                + "\n"
            )
            mlflow.log_artifacts(str(stage))
            stage.rename(destination)
    return run_id


def load_checkpoint(path: Path) -> EcgCnn:
    model = EcgCnn()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--lock", type=Path, default=Path("uv.lock"))
    parser.add_argument("--label-approval", required=True)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--comparison", action="store_true")
    parser.add_argument("--start-training", action="store_true", required=True)
    args = parser.parse_args()
    configure_logging()
    if args.device == "cuda":
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    run_id = train(
        load_cache(args.cache),
        args.output,
        TrainingSettings(
            args.seed,
            args.epochs,
            args.batch_size,
            args.learning_rate,
            cast(str, args.device),
        ),
        commit=args.commit,
        lock=args.lock,
        label_approval=args.label_approval,
        tracking_uri=args.tracking_uri,
        comparison=args.comparison,
    )
    print(json.dumps({"run_id": run_id}))
