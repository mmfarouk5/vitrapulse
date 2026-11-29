"""Train the baseline on the prepared training split and save a validation checkpoint."""

import argparse
import json
import logging
import math
import subprocess
from pathlib import Path
from time import monotonic
from uuid import uuid4

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from vitrapulse.logging import configure_logging
from vitrapulse.model import BaselineCNN, ECGDataset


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
    epochs: int,
    seed: int,
    batch_size: int,
    learning_rate: float,
    device: str,
    code_revision: str,
) -> Path:
    if (
        epochs < 1
        or batch_size < 1
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Expected positive epochs, batch size and learning rate")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("A CUDA device is required for this training run")
    dataset = ECGDataset(directory, "train")
    run_id = str(uuid4())
    logger = logging.LoggerAdapter(
        logging.getLogger("vitrapulse.train"), {"correlation_id": run_id}
    )
    torch.manual_seed(seed)
    model = BaselineCNN().to(device)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    output.mkdir(parents=True, exist_ok=True)
    settings = {
        "run_id": run_id,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "device": device,
        "dataset_version": dataset.dataset_version,
        "code_revision": code_revision,
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    logger.info(
        "Training started seed=%d device=%s examples=%d", seed, device, len(dataset)
    )
    for epoch in range(epochs):
        started = monotonic()
        total = 0.0
        entries = updates = 0
        for signal, labels, mask, _ in loader:
            loss = step(
                model, optimizer, signal.to(device), labels.to(device), mask.to(device)
            )
            if loss is not None:
                valid = int(mask.sum())
                total += loss * valid
                entries += valid
                updates += 1
        if not entries:
            raise ValueError("Training epoch has no usable targets")
        logger.info(
            "Epoch %d masked_bce=%.7f valid_entries=%d updates=%d elapsed_s=%.3f",
            epoch + 1,
            total / entries,
            entries,
            updates,
            monotonic() - started,
        )
    checkpoint = output / "checkpoint.pt"
    torch.save({"weights": model.state_dict(), "settings": settings}, checkpoint)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--code-revision")
    args = parser.parse_args()
    revision = args.code_revision
    if not revision:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    configure_logging()
    train(
        args.dataset,
        args.output,
        epochs=args.epochs,
        seed=args.seed,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device,
        code_revision=revision,
    )


if __name__ == "__main__":
    main()
