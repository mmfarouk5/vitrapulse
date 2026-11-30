"""Fit thresholds on validation or evaluate a frozen bundle on the held-out test."""

import argparse
import hashlib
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
from vitrapulse.experiment import (
    TRACKING_OPTIONS,
    TRAINING_OPTIONS,
    add_options,
    load_experiment,
    with_overrides,
)
from vitrapulse.labels import LABEL_ORDER
from vitrapulse.logging import configure_logging
from vitrapulse.model import ECGDataset
from vitrapulse.models import model_from_settings
from vitrapulse.tracking import log_metrics, log_parameters, run_logger, tracked_run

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
    device = next(model.parameters()).device
    for batch, y, mask, ids, *demographics in DataLoader(dataset, batch_size=64):
        scores.append(
            torch.sigmoid(
                model(
                    batch.to(device),
                    *(features.to(device) for features in demographics),
                )
            )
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


def _summary_metrics(report: dict) -> dict:
    return {
        **{
            f"macro_{name}": metric["value"] for name, metric in report["macro"].items()
        },
        **{
            f"{label}_{name}": value
            for label, target in report["per_target"].items()
            for name, value in target.items()
        },
    }


def validate(
    directory: Path,
    checkpoint: Path,
    output: Path,
    *,
    demographics: Path | None = None,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    run_name: str | None = None,
) -> dict:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["settings"]
    if demographics is not None and config.get("demographics") is None:
        raise ValueError("The checkpoint does not use demographic features")
    dataset = ECGDataset(
        directory,
        "validation",
        demographics=demographics,
        demographic_settings=config.get("demographics"),
    )
    if config["dataset_version"] != dataset.dataset_version:
        raise ValueError("Validation dataset differs from training dataset")
    model = model_from_settings(config)
    model.load_state_dict(state["weights"])
    report = validate_model(
        model,
        dataset,
        config,
        output,
        tracking_directory=output,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        run_name=run_name,
    )
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def validate_model(
    model: torch.nn.Module,
    dataset: ECGDataset,
    config: dict,
    output: Path,
    *,
    tracking_directory: Path,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    run_name: str | None = None,
) -> dict:
    """Fit thresholds for a trained model and export its frozen bundle."""
    selection = {
        key: config[key]
        for key in ("selection_metric", "best_epoch", "best_validation_bce")
        if key in config
    }
    with tracked_run(
        tracking_directory,
        "validation",
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        run_name=run_name,
        training_run_id=config.get("mlflow_run_id"),
    ) as (client, run_id):
        log_parameters(
            client,
            run_id,
            {
                **{key: config[key] for key in TRAINING_OPTIONS if key in config},
                "architecture": model.architecture,
                "model_config": model.model_config,
                "dataset_version": dataset.dataset_version,
                "code_revision": config["code_revision"],
                **(
                    {"demographics": config["demographics"]}
                    if "demographics" in config
                    else {}
                ),
            },
        )
        data = predict(model, dataset)
        thresholds, reasons = fit_thresholds(data)
        meta = metadata(
            thresholds,
            dataset.dataset_version,
            config["code_revision"],
            model=model,
            demographics=config.get("demographics"),
        )
        meta.update(
            threshold_policy=reasons,
            run_id=config["run_id"],
            mlflow_run_id=config.get("mlflow_run_id"),
            validation_run_id=run_id,
            **selection,
        )
        report = metrics(data, thresholds)
        report.update(
            thresholds=thresholds,
            threshold_policy=reasons,
            mlflow_run_id=run_id,
            **selection,
        )
        bundle = save_bundle(output / "bundle.pt", model, meta)
        log_metrics(client, run_id, _summary_metrics(report))
        client.log_dict(
            run_id, dict(zip(LABEL_ORDER, thresholds, strict=True)), "thresholds.json"
        )
        client.log_dict(run_id, report, "validation.json")
        client.log_artifact(run_id, str(bundle))
        run_logger("vitrapulse.evaluation", run_id).info(
            "Validation complete examples=%d architecture=%s",
            len(dataset),
            model.architecture,
        )
    return report


def compare_baseline(report: dict, path: Path) -> dict:
    """Compare aggregate test metrics from the same labeled ECG cohort."""
    encoded = path.read_bytes()
    baseline = json.loads(encoded)
    if (
        baseline.get("split") != "test"
        or baseline.get("dataset_version", report["dataset_version"])
        != report["dataset_version"]
    ):
        raise ValueError("Expected a baseline test report for the same dataset")

    def difference(candidate, reference):
        if candidate is None or reference is None:
            return None
        return candidate - reference

    per_target = {}
    for label, current in report["per_target"].items():
        previous = baseline.get("per_target", {}).get(label)
        if previous is None or any(
            current[key] != previous.get(key)
            for key in ("support", "positives", "negatives", "masked")
        ):
            raise ValueError("Baseline test report has different per-label support")
        per_target[label] = {
            key: difference(current[key], previous[key]) for key in METRICS
        }

    return {
        "report_sha256": hashlib.sha256(encoded).hexdigest(),
        "mlflow_run_id": baseline.get("mlflow_run_id"),
        "macro_delta": {
            key: difference(values["value"], baseline["macro"][key]["value"])
            for key, values in report["macro"].items()
        },
        "per_target_delta": per_target,
    }


def held_out(
    directory: Path,
    bundle: Path,
    output: Path,
    repetitions: int,
    seed: int,
    *,
    demographics: Path | None = None,
    baseline_report: Path | None = None,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    run_name: str | None = None,
) -> None:
    model, meta = load_bundle(bundle)
    if demographics is not None and meta.get("demographics") is None:
        raise ValueError("The frozen bundle does not use demographic features")
    dataset = ECGDataset(
        directory,
        "test",
        demographics=demographics,
        demographic_settings=meta.get("demographics"),
    )
    if meta["dataset_version"] != dataset.dataset_version:
        raise ValueError("Test dataset differs from frozen bundle dataset")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tracked_run(
        output.parent,
        "test",
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        run_name=run_name,
        training_run_id=meta.get("mlflow_run_id"),
    ) as (client, run_id):
        log_parameters(
            client,
            run_id,
            {
                "architecture": model.architecture,
                "model_config": model.model_config,
                "dataset_version": dataset.dataset_version,
                "code_revision": meta["code_revision"],
                "bootstrap_repetitions": repetitions,
                "seed": seed,
                **(
                    {"demographics": meta["demographics"]}
                    if "demographics" in meta
                    else {}
                ),
            },
        )
        data = predict(model, dataset)
        report = metrics(data, meta["thresholds"])
        report["dataset_version"] = dataset.dataset_version
        if baseline_report is not None:
            report["baseline_comparison"] = compare_baseline(report, baseline_report)
        report["patient_bootstrap"] = bootstrap(
            data, meta["thresholds"], repetitions, seed
        )
        report["mlflow_run_id"] = run_id
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        log_metrics(client, run_id, _summary_metrics(report))
        client.log_dict(run_id, report, "test.json")
        run_logger("vitrapulse.evaluation", run_id).info(
            "Held-out evaluation complete examples=%d architecture=%s",
            len(dataset),
            model.architecture,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    val = commands.add_parser("validate")
    val.add_argument("--dataset", type=Path, required=True)
    val.add_argument("--demographics", type=Path)
    val.add_argument("--checkpoint", type=Path, required=True)
    val.add_argument("--output", type=Path, required=True)
    test = commands.add_parser("test")
    test.add_argument("--dataset", type=Path, required=True)
    test.add_argument("--demographics", type=Path)
    test.add_argument("--baseline-report", type=Path)
    test.add_argument("--bundle", type=Path, required=True)
    test.add_argument("--output", type=Path, required=True)
    test.add_argument("--bootstrap", type=int, default=1000)
    test.add_argument("--seed", type=int, default=42)
    for command in (val, test):
        command.add_argument("--config", type=Path, help="TOML tracking settings")
        add_options(command, TRACKING_OPTIONS)
    args = parser.parse_args()
    configure_logging()
    try:
        config = load_experiment(args.config)
        tracking = with_overrides(config.tracking, args, TRACKING_OPTIONS)
        if args.command == "validate":
            validate(
                args.dataset,
                args.checkpoint,
                args.output,
                demographics=args.demographics,
                **tracking,
            )
        else:
            held_out(
                args.dataset,
                args.bundle,
                args.output,
                args.bootstrap,
                args.seed,
                demographics=args.demographics,
                baseline_report=args.baseline_report,
                **tracking,
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
