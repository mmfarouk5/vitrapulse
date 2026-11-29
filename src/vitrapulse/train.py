"""Train a configured ECG model on the prepared training split."""

import argparse
import json
import math
import subprocess
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from vitrapulse.bundle import save_model_state
from vitrapulse.experiment import (
    TRACKING_OPTIONS,
    TRAINING_OPTIONS,
    add_options,
    load_experiment,
    with_overrides,
)
from vitrapulse.logging import configure_logging
from vitrapulse.model import ECGDataset
from vitrapulse.models import DEFAULT_ARCHITECTURE, build_model
from vitrapulse.preprocess import PREPROCESSING_VERSION
from vitrapulse.tracking import (
    SPLIT_POLICY,
    log_metrics,
    log_parameters,
    run_logger,
    tracked_run,
)


def masked_loss(logits, targets, mask):
    """Undefined for an all-masked batch. The caller then skips the optimizer."""
    valid = mask.bool()
    if not valid.any():
        return None
    return F.binary_cross_entropy_with_logits(logits[valid], targets[valid])


def step(model, optimizer, signal, targets, mask):
    optimizer.zero_grad(set_to_none=True)
    if not mask.any():
        return None
    loss = masked_loss(model(signal), targets, mask)
    loss.backward()
    optimizer.step()
    return loss.detach().item()


def train(
    directory: Path,
    output: Path,
    *,
    code_revision: str,
    epochs: int = 1,
    seed: int = 17,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    device: str = "cpu",
    architecture: str = DEFAULT_ARCHITECTURE,
    model_config: dict | None = None,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    run_name: str | None = None,
) -> Path:
    if (
        epochs < 1
        or batch_size < 1
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Expected positive epochs, batch size and learning rate")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("Expected nonnegative finite weight decay")
    if device not in {"cpu", "cuda"}:
        raise ValueError("Training device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("A CUDA device is required for this training run")
    torch.manual_seed(seed)
    model = build_model(architecture, model_config).to(device)
    dataset = ECGDataset(directory, "train")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    output.mkdir(parents=True, exist_ok=True)
    settings = {
        "architecture": model.architecture,
        "model_config": model.model_config,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "optimizer": "AdamW",
        "device": device,
        "dataset_version": dataset.dataset_version,
        "code_revision": code_revision,
        "preprocessing_version": PREPROCESSING_VERSION,
        "split_policy": SPLIT_POLICY,
    }
    with tracked_run(
        output,
        "training",
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        run_name=run_name,
    ) as (client, run_id):
        log_parameters(client, run_id, settings)
        settings.update(run_id=run_id, mlflow_run_id=run_id)
        (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        logger = run_logger("vitrapulse.train", run_id)
        logger.info(
            "Training started seed=%d device=%s examples=%d architecture=%s",
            seed,
            device,
            len(dataset),
            model.architecture,
        )
        for epoch in range(1, epochs + 1):
            started = monotonic()
            total = 0.0
            entries = updates = 0
            for signal, labels, mask, _ in loader:
                loss = step(
                    model,
                    optimizer,
                    signal.to(device),
                    labels.to(device),
                    mask.to(device),
                )
                if loss is not None:
                    valid = int(mask.sum())
                    total += loss * valid
                    entries += valid
                    updates += 1
            if not entries:
                raise ValueError("Training epoch has no usable targets")
            elapsed = monotonic() - started
            log_metrics(
                client,
                run_id,
                {
                    "masked_bce": total / entries,
                    "valid_entries": entries,
                    "updates": updates,
                    "elapsed_s": elapsed,
                },
                step=epoch,
            )
            logger.info(
                "Epoch %d masked_bce=%.7f valid_entries=%d updates=%d elapsed_s=%.3f",
                epoch,
                total / entries,
                entries,
                updates,
                elapsed,
            )
        checkpoint = output / "checkpoint.pt"
        save_model_state(
            checkpoint, {"weights": model.state_dict(), "settings": settings}
        )
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="TOML experiment settings")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_options(parser, TRAINING_OPTIONS | TRACKING_OPTIONS)
    parser.add_argument("--code-revision")
    args = parser.parse_args()
    revision = args.code_revision
    if not revision:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    configure_logging()
    try:
        config = load_experiment(args.config)
        train(
            args.dataset,
            args.output,
            architecture=config.architecture,
            model_config=config.model,
            code_revision=revision,
            **with_overrides(config.training, args, TRAINING_OPTIONS),
            **with_overrides(config.tracking, args, TRACKING_OPTIONS),
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
