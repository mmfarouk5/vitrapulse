"""Train and export the ECG model with the lowest validation loss."""

import argparse
import json
import math
import subprocess
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from vitrapulse.evaluation import validate_model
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
    training_tracking_directory,
)


def step(
    model, optimizer, signal, targets, *demographics, grad_clip: float | None = None
):
    optimizer.zero_grad(set_to_none=True)
    loss = F.binary_cross_entropy_with_logits(model(signal, *demographics), targets)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return loss.detach().item()


@torch.inference_mode()
def validation_loss(model, loader, device):
    model.eval()
    total = 0.0
    entries = 0
    for signal, targets, _, _, *demographics in loader:
        loss = F.binary_cross_entropy_with_logits(
            model(
                signal.to(device), *(features.to(device) for features in demographics)
            ),
            targets.to(device),
            reduction="sum",
        )
        total += loss.item()
        entries += targets.numel()
    loss = total / entries
    if not math.isfinite(loss):
        raise ValueError("Validation loss must be finite")
    return loss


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
    grad_clip: float | None = None,
    device: str = "cpu",
    architecture: str = DEFAULT_ARCHITECTURE,
    model_config: dict | None = None,
    demographics: Path | None = None,
    expected_dataset_version: str | None = None,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    run_name: str | None = None,
    tracking_directory: Path | None = None,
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
    if grad_clip is not None and (not math.isfinite(grad_clip) or grad_clip <= 0):
        raise ValueError("Expected positive finite gradient clip norm")
    if device not in {"cpu", "cuda"}:
        raise ValueError("Training device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("A CUDA device is required for this training run")
    torch.manual_seed(seed)
    model = build_model(architecture, model_config).to(device)
    if bool(model.demographic_features) != (demographics is not None):
        raise ValueError(
            "Select the age-and-sex architecture together with --demographics"
        )
    dataset = ECGDataset(
        directory, "train", require_complete_labels=True, demographics=demographics
    )
    if (
        expected_dataset_version is not None
        and dataset.dataset_version != expected_dataset_version
    ):
        raise ValueError("Training dataset differs from the expected baseline dataset")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation = ECGDataset(
        directory,
        "validation",
        require_complete_labels=True,
        demographics=demographics,
        demographic_settings=dataset.demographic_settings,
    )
    validation_loader = DataLoader(
        validation, batch_size=batch_size, generator=torch.Generator().manual_seed(seed)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    tracking_output = tracking_directory or training_tracking_directory(output)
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
        "selection_metric": "validation_bce",
    }
    if grad_clip is not None:
        settings["grad_clip"] = grad_clip
    if dataset.demographic_settings is not None:
        settings["demographics"] = dataset.demographic_settings
    with tracked_run(
        tracking_output,
        "training",
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        run_name=run_name,
    ) as (client, run_id):
        log_parameters(client, run_id, settings)
        settings.update(run_id=run_id, mlflow_run_id=run_id)
        logger = run_logger("vitrapulse.train", run_id)
        logger.info(
            "Training started seed=%d device=%s examples=%d architecture=%s",
            seed,
            device,
            len(dataset),
            model.architecture,
        )
        best_loss = math.inf
        best_epoch = 0
        best_weights = {}
        for epoch in range(1, epochs + 1):
            model.train()
            started = monotonic()
            total = 0.0
            entries = updates = 0
            for signal, labels, _, _, *demographics_batch in loader:
                loss = step(
                    model,
                    optimizer,
                    signal.to(device),
                    labels.to(device),
                    *(features.to(device) for features in demographics_batch),
                    grad_clip=grad_clip,
                )
                total += loss * labels.numel()
                entries += labels.numel()
                updates += 1
            val_loss = validation_loss(model, validation_loader, device)
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                best_weights = {
                    name: tensor.to("cpu", copy=True)
                    for name, tensor in model.state_dict().items()
                }
            elapsed = monotonic() - started
            log_metrics(
                client,
                run_id,
                {
                    "bce": total / entries,
                    "validation_bce": val_loss,
                    "label_entries": entries,
                    "updates": updates,
                    "elapsed_s": elapsed,
                },
                step=epoch,
            )
            logger.info(
                "Epoch %d bce=%.7f validation_bce=%.7f "
                "label_entries=%d updates=%d elapsed_s=%.3f",
                epoch,
                total / entries,
                val_loss,
                entries,
                updates,
                elapsed,
            )
        selection = {"best_epoch": best_epoch, "best_validation_bce": best_loss}
        settings.update(selection)
        log_metrics(client, run_id, selection)
        logger.info("Selected epoch %d validation_bce=%.7f", best_epoch, best_loss)
    model.cpu().load_state_dict(best_weights)
    report = validate_model(
        model,
        validation,
        settings,
        output,
        tracking_directory=tracking_output,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
    )
    if tracking_directory is not None:
        tracking_output.mkdir(parents=True, exist_ok=True)
        (tracking_output / "validation.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    return output / "bundle.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="TOML experiment settings")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--demographics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tracking-directory", type=Path)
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
            demographics=args.demographics,
            code_revision=revision,
            tracking_directory=args.tracking_directory,
            **with_overrides(config.training, args, TRAINING_OPTIONS),
            **with_overrides(config.tracking, args, TRACKING_OPTIONS),
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
