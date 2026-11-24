"""Fit thresholds on validation or evaluate a frozen bundle on the held-out test."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from vitrapulse.bundle import load_bundle, metadata, save_bundle
from vitrapulse.labels import LABEL_ORDER
from vitrapulse.model import BaselineCNN, ECGDataset

METRICS = ("auroc", "average_precision", "sensitivity", "specificity", "precision")


@dataclass(frozen=True)
class Predictions:
    split: str
    scores: np.ndarray
    labels: np.ndarray
    masks: np.ndarray
    patients: np.ndarray

    def __post_init__(self):
        if self.scores.shape != (len(self.patients), len(LABEL_ORDER)) or any(
            v.shape != self.scores.shape for v in (self.labels, self.masks)
        ):
            raise ValueError(
                "Predictions require one patient and seven aligned targets per row"
            )
        if (
            not np.isfinite(self.scores).all()
            or ((self.scores < 0) | (self.scores > 1)).any()
        ):
            raise ValueError("Expected finite sigmoid probabilities")
        if (
            not np.isin(self.labels, [0, 1]).all()
            or not np.isin(self.masks, [0, 1]).all()
        ):
            raise ValueError("Labels and masks must be binary")

    def subset(self, indices):
        return Predictions(
            self.split,
            self.scores[indices],
            self.labels[indices],
            self.masks[indices],
            self.patients[indices],
        )


@torch.inference_mode()
def predict(model, dataset: ECGDataset) -> Predictions:
    model.eval()
    scores, labels, masks, patients = [], [], [], []
    for batch, y, mask, ids in DataLoader(dataset, batch_size=64):
        scores.append(
            torch.sigmoid(model(batch.to(next(model.parameters()).device)))
            .cpu()
            .numpy()
        )
        labels.append(y.numpy())
        masks.append(mask.numpy())
        patients.append(ids.numpy())
    return Predictions(
        dataset.split, *(np.concatenate(a) for a in (scores, labels, masks, patients))
    )


def fit_thresholds(data: Predictions) -> tuple[list[float], list[str]]:
    """Maximize per-label F1; break ties with the highest threshold."""
    if data.split != "validation":
        raise ValueError("Threshold fitting requires the validation split")
    thresholds, reasons = [], []
    for j in range(len(LABEL_ORDER)):
        valid = data.masks[:, j].astype(bool)
        y, p = data.labels[valid, j], data.scores[valid, j]
        if np.unique(y).size < 2:
            thresholds.append(0.5)
            reasons.append("fallback_insufficient_classes")
            continue
        precision, recall, cuts = precision_recall_curve(y, p)
        denom = precision[:-1] + recall[:-1]
        f1 = np.divide(
            2 * precision[:-1] * recall[:-1],
            denom,
            out=np.zeros_like(denom),
            where=denom > 0,
        )
        thresholds.append(float(cuts[np.flatnonzero(f1 == f1.max())[-1]]))
        reasons.append("maximum_validation_f1_highest_tie")
    return thresholds, reasons


def metrics(data: Predictions, thresholds: list[float]) -> dict:
    if len(thresholds) != len(LABEL_ORDER):
        raise ValueError("Expected seven thresholds")
    targets = {}
    for j, name in enumerate(LABEL_ORDER):
        valid = data.masks[:, j].astype(bool)
        y = data.labels[valid, j].astype(bool)
        scores = data.scores[valid, j]
        positive = scores >= thresholds[j]
        pos, neg = int(y.sum()), int((~y).sum())
        tp, tn = int((y & positive).sum()), int((~y & ~positive).sum())
        targets[name] = {
            "support": len(y),
            "positives": pos,
            "negatives": neg,
            "masked": int((~valid).sum()),
            "auroc": float(roc_auc_score(y, scores)) if pos and neg else None,
            "average_precision": float(average_precision_score(y, scores))
            if pos
            else None,
            "sensitivity": tp / pos if pos else None,
            "specificity": tn / neg if neg else None,
            "precision": tp / int(positive.sum()) if positive.any() else None,
        }
    macro = {}
    for metric in ("auroc", "average_precision"):
        values = [row[metric] for row in targets.values() if row[metric] is not None]
        macro[metric] = {
            "value": float(np.mean(values)) if values else None,
            "defined_labels": len(values),
        }
    return {"split": data.split, "per_target": targets, "macro": macro}


def bootstrap(
    data: Predictions, thresholds: list[float], repetitions: int, seed: int
) -> dict:
    """Sample patients with replacement; every sampled patient brings all their ECGs."""
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive")
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for index, patient in enumerate(data.patients):
        groups[patient].append(index)
    clusters = list(groups.values())
    if not clusters:
        raise ValueError("Bootstrap requires patients")
    values = defaultdict(list)
    for _ in range(repetitions):
        sampled = rng.integers(len(clusters), size=len(clusters))
        idx = np.concatenate([clusters[i] for i in sampled])
        summary = metrics(data.subset(idx), thresholds)
        for name, target in summary["per_target"].items():
            for metric in METRICS:
                values[f"{name}/{metric}"].append(target[metric])
        for metric, info in summary["macro"].items():
            values[f"macro/{metric}"].append(info["value"])
    intervals = {}
    for key, draws in values.items():
        valid = [v for v in draws if v is not None]
        intervals[key] = {
            "bounds": np.quantile(valid, [0.025, 0.975]).tolist() if valid else None,
            "defined_draws": len(valid),
        }
    return {
        "method": "patient_cluster_percentile_95",
        "seed": seed,
        "repetitions": repetitions,
        "patients": len(clusters),
        "intervals": intervals,
    }


def validate(directory: Path, checkpoint: Path, output: Path) -> dict:
    dataset = ECGDataset(directory, "validation")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["settings"]
    if config["dataset_version"] != dataset.dataset_version:
        raise ValueError("Validation dataset differs from training dataset")
    model = BaselineCNN()
    model.load_state_dict(state["weights"])
    data = predict(model, dataset)
    thresholds, reasons = fit_thresholds(data)
    meta = metadata(thresholds, dataset.dataset_version, config["code_revision"])
    meta["threshold_policy"] = reasons
    meta["run_id"] = config["run_id"]
    output.mkdir(parents=True, exist_ok=True)
    report = metrics(data, thresholds)
    report.update(thresholds=thresholds, threshold_policy=reasons)
    (output / "validation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    save_bundle(output / "bundle.pt", model, meta)
    return report


def held_out(directory: Path, bundle: Path, output: Path, repetitions: int, seed: int):
    model, meta = load_bundle(bundle)
    dataset = ECGDataset(directory, "test")
    if meta["dataset_version"] != dataset.dataset_version:
        raise ValueError("Test dataset differs from frozen bundle dataset")
    data = predict(model, dataset)
    report = metrics(data, meta["thresholds"])
    report["patient_bootstrap"] = bootstrap(data, meta["thresholds"], repetitions, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    val = commands.add_parser("validate")
    val.add_argument("--dataset", type=Path, required=True)
    val.add_argument("--checkpoint", type=Path, required=True)
    val.add_argument("--output", type=Path, required=True)
    test = commands.add_parser("test")
    test.add_argument("--dataset", type=Path, required=True)
    test.add_argument("--bundle", type=Path, required=True)
    test.add_argument("--output", type=Path, required=True)
    test.add_argument("--bootstrap", type=int, default=1000)
    test.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.command == "validate":
        validate(args.dataset, args.checkpoint, args.output)
    else:
        held_out(args.dataset, args.bundle, args.output, args.bootstrap, args.seed)


if __name__ == "__main__":
    main()
