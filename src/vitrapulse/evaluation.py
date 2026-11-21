"""Compare development predictions, freeze thresholds, and evaluate a locked package."""

import json
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader

from vitrapulse.data.artifacts import json_bytes, publish_artifact
from vitrapulse.data.cache import Cache, load_cache
from vitrapulse.data.ptbxl import sha256_file
from vitrapulse.data.targets import Split
from vitrapulse.labels.mapping import LABEL_ORDER
from vitrapulse.logging import Progress, configure_logging, operation
from vitrapulse.serving import load_package, score_logits
from vitrapulse.training import ModelInputs, load_checkpoint, training_data

type Scores = NDArray[np.float64]


@dataclass(frozen=True)
class Predictions:
    scores: Scores
    targets: NDArray[np.uint8]
    known: NDArray[np.bool_]
    patients: NDArray[np.int64]
    ecgs: NDArray[np.int64]

    def take(self, rows: NDArray[np.bool_] | NDArray[np.int64]) -> "Predictions":
        return Predictions(
            self.scores[rows],
            self.targets[rows],
            self.known[rows],
            self.patients[rows],
            self.ecgs[rows],
        )


def calculate_metrics(
    data: Predictions, thresholds: tuple[float, ...]
) -> dict[str, object]:
    if len(thresholds) != len(LABEL_ORDER):
        raise ValueError("Expected seven thresholds")
    classes: dict[str, dict[str, float | int | None]] = {}
    aucs, aps = [], []
    for i, label in enumerate(LABEL_ORDER):
        known = data.known[:, i]
        y, s = data.targets[known, i].astype(bool), data.scores[known, i]
        pos, neg = int(y.sum()), int((~y).sum())
        guessed = s >= thresholds[i]
        tp, fp = int((guessed & y).sum()), int((guessed & ~y).sum())
        auc, ap = None, None
        if pos:
            _, cum_pos, cum_neg = _curve(y, s)
            recall = np.r_[0.0, cum_pos / pos]
            precision = cum_pos / (cum_pos + cum_neg)
            ap = float(np.sum(np.diff(recall) * precision))
            aps.append(ap)
            if neg:
                auc = float(np.trapezoid(recall, np.r_[0.0, cum_neg / neg]))
                aucs.append(auc)
        classes[label] = {
            "known_positive": pos,
            "known_negative": neg,
            "unknown": int((~known).sum()),
            "auroc": auc,
            "average_precision": ap,
            "f1": 2 * tp / (pos + tp + fp) if pos else None,
            "sensitivity": tp / pos if pos else None,
            "specificity": (neg - fp) / neg if neg else None,
            "false_positives_per_100_ecgs": 100 * fp / len(y) if len(y) else None,
        }
    return {
        "macro_auroc": float(np.mean(aucs)) if aucs else None,
        "macro_average_precision": float(np.mean(aps)) if aps else None,
        "classes": classes,
    }


def _curve(
    y: NDArray[np.bool_], scores: Scores
) -> tuple[Scores, NDArray[np.int64], NDArray[np.int64]]:
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    last = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(ordered) - 1]
    positives = np.cumsum(y[order], dtype=np.int64)[last]
    return ordered[last], positives, last + 1 - positives


def f1_thresholds(data: Predictions) -> tuple[float, ...]:
    values = []
    for i, label in enumerate(LABEL_ORDER):
        known = data.known[:, i]
        y = data.targets[known, i].astype(bool)
        if not y.any() or y.all():
            raise ValueError(f"Threshold tuning requires both outcomes for {label}")
        scores, tp, fp = _curve(y, data.scores[known, i])
        values.append(float(scores[np.argmax(2 * tp / (int(y.sum()) + tp + fp))]))
    return tuple(values)


def patient_groups(data: Predictions, seed: int, groups: int) -> NDArray[np.int64]:
    if groups < 2 or len(np.unique(data.patients)) < groups:
        raise ValueError("Insufficient patients for the requested groups")
    patients = sorted(
        set(map(int, data.patients)),
        key=lambda p: sha256(f"{seed}:{p}".encode()).digest(),
    )
    mapping = {patient: i % groups for i, patient in enumerate(patients)}
    return np.asarray(
        [mapping[int(patient)] for patient in data.patients], dtype=np.int64
    )


def _has_outcomes(data: Predictions) -> bool:
    return bool(
        (data.known & (data.targets == 1)).any(axis=0).all()
        and (data.known & (data.targets == 0)).any(axis=0).all()
    )


def _validated_predictions(path: Path) -> tuple[Predictions, dict[str, str]]:
    with np.load(path, allow_pickle=False) as artifact:
        order = np.argsort(artifact["ecgs"])
        rows = Predictions(
            artifact["scores"][order].astype(np.float64),
            artifact["targets"][order],
            artifact["known"][order],
            artifact["patients"][order],
            artifact["ecgs"][order],
        )
        metadata: dict[str, str] = json.loads(artifact["metadata"].item())
    shape = (len(rows.ecgs), len(LABEL_ORDER))
    if (
        rows.scores.shape != shape
        or rows.targets.shape != shape
        or rows.known.shape != shape
        or rows.ecgs.ndim != 1
        or rows.patients.shape != rows.ecgs.shape
        or rows.patients.dtype != np.int64
        or rows.ecgs.dtype != np.int64
        or not len(rows.ecgs)
        or len(np.unique(rows.ecgs)) != len(rows.ecgs)
        or rows.known.dtype != np.bool_
        or not np.isin(rows.targets, (0, 1)).all()
        or not np.isfinite(rows.scores).all()
        or not ((0 <= rows.scores) & (rows.scores <= 1)).all()
    ):
        raise ValueError("Invalid prediction artifact")
    return rows, metadata


@operation("evaluation.predict")
def predict(
    cache: Cache, run_dir: Path, split: Split
) -> tuple[Predictions, dict[str, str]]:
    run = json.loads((run_dir / "run.json").read_bytes())
    checkpoint = run_dir / "checkpoint.pt"
    if (
        run["cache_sha256"] != cache.manifest_sha256
        or tuple(run["class_order"]) != LABEL_ORDER
        or run["checkpoint_sha256"] != sha256_file(checkpoint)
    ):
        raise ValueError("Run, cache, or checkpoint version does not match")
    if split == "validation":
        _, cohort = training_data(cache)
    elif split == "test":
        train, validation = training_data(cache)
        cohort = cache.split("test")
        for development in (train, validation):
            if (
                np.intersect1d(development.patient_ids, cohort.patient_ids).size
                or np.intersect1d(development.ecg_ids, cohort.ecg_ids).size
            ):
                raise ValueError("Fold 10 overlaps development")
    else:
        raise ValueError("Prediction split must be validation or final test")
    if not len(cohort.ecg_ids):
        raise ValueError("Prediction cohort is empty")
    model = load_checkpoint(checkpoint)
    batches = []
    with torch.inference_mode():
        loader = DataLoader(ModelInputs(cohort, cache.normalization), batch_size=64)
        progress = Progress("evaluation.predict", len(cohort.ecg_ids))
        completed = 0
        for waves, _, _ in loader:
            batches.append(score_logits(model(waves).numpy().astype(np.float64)))
            completed += len(waves)
            progress.update(completed)
    return Predictions(
        np.concatenate(batches).astype(np.float64),
        cohort.targets,
        cohort.mask,
        cohort.patient_ids,
        cohort.ecg_ids,
    ), {
        "run_id": run["run_id"],
        "split": split,
        "checkpoint_sha256": run["checkpoint_sha256"],
        "cache_sha256": cache.manifest_sha256,
        "import_sha256": cache.import_sha256,
        "targets_sha256": cache.target_manifest_sha256,
    }


def compare(candidates: list[Path], output: Path, *, seed: int, quality: Path) -> str:
    if not candidates:
        raise ValueError("Provide development predictions for each candidate")
    policy = json.loads(quality.read_text())
    floor = float(policy["macro_auroc_floor"])
    if (
        not 0 <= floor <= 1
        or not str(policy["approval"]).strip()
        or not str(policy["comparator_run_id"]).strip()
    ):
        raise ValueError(
            "Record the quality floor, comparator, and ML/platform approval"
        )
    loaded = [_validated_predictions(path) for path in candidates]
    if any(
        meta["split"] != "validation"
        or meta["import_sha256"] != loaded[0][1]["import_sha256"]
        or meta["targets_sha256"] != loaded[0][1]["targets_sha256"]
        for _, meta in loaded
    ):
        raise ValueError(
            "Comparisons require one validation release and target mapping"
        )
    by_run = {
        meta["run_id"]: (pred, meta, path)
        for (pred, meta), path in zip(loaded, candidates, strict=True)
    }
    if len(by_run) != len(candidates) or policy["comparator_run_id"] not in by_run:
        raise ValueError("Require unique runs including the release comparator")
    common = loaded[0][0].ecgs
    for pred, _ in loaded[1:]:
        common = np.intersect1d(common, pred.ecgs)
    if not len(common):
        raise ValueError("Candidates do not have matched ECGs")
    aligned = {
        k: data.take(np.searchsorted(data.ecgs, common))
        for k, (data, _, _) in by_run.items()
    }
    first = next(iter(aligned.values()))
    if any(
        not np.array_equal(data.patients, first.patients)
        or not np.array_equal(data.targets, first.targets)
        or not np.array_equal(data.known, first.known)
        for data in aligned.values()
    ):
        raise ValueError("Matched ECGs disagree on patient or target evidence")
    groups = patient_groups(first, seed, 2)
    development = [(groups == 0, groups == 1)]
    if not all(_has_outcomes(first.take(rows)) for rows in development[0]):
        groups = patient_groups(first, seed, min(5, len(np.unique(first.patients))))
        development = [(groups != fold, groups == fold) for fold in np.unique(groups)]
        if not _has_outcomes(first) or not all(
            _has_outcomes(first.take(fit)) for fit, _ in development
        ):
            raise ValueError(
                "Insufficient patient-grouped support for threshold tuning"
            )

    def selection_report(data: Predictions) -> dict[str, object]:
        if len(development) == 1:
            return calculate_metrics(data.take(development[0][0]), (0.5,) * 7)
        # These scores already come from a model fitted on folds 1–8.
        # Cross-fit F1 thresholds on development patients and score held-out patients.
        fold_scores = np.empty_like(data.scores)
        folds = []
        for fit, held_out in development:
            tuned = f1_thresholds(data.take(fit))
            fold_scores[held_out] = data.scores[held_out]
            folds.append(calculate_metrics(data.take(held_out), tuned))
        return {
            **calculate_metrics(
                Predictions(
                    fold_scores, data.targets, data.known, data.patients, data.ecgs
                ),
                (0.5,) * 7,
            ),
            "patient_grouped_folds": folds,
        }

    reports = {run_id: selection_report(data) for run_id, data in aligned.items()}
    selection_scores = {
        run_id: cast(float | None, report["macro_auroc"])
        for run_id, report in reports.items()
    }
    viable = {
        run_id: auc for run_id, auc in selection_scores.items() if auc is not None
    }
    selected = max(
        viable,
        key=lambda run_id: (
            viable[run_id],
            run_id == policy["comparator_run_id"],
            run_id,
        ),
    )
    report = {
        "selected": selected,
        "seed": seed,
        "matched_ecgs": len(common),
        "patient_grouping": "holdout"
        if len(development) == 1
        else "grouped_cross_validation",
        "policy": policy,
        "comparisons": reports,
        "prediction_sha256": {
            run_id: sha256_file(path) for run_id, (_, _, path) in by_run.items()
        },
    }
    if viable[selected] < floor:
        publish_artifact(output, {"development.json": json_bytes(report)})
        raise ValueError("No candidate met the approved quality floor")
    tuning = (
        aligned[selected].take(development[0][1])
        if len(development) == 1
        else aligned[selected]
    )
    thresholds = f1_thresholds(tuning)
    frozen = json_bytes(
        {
            "version": 1,
            **by_run[selected][1],
            "class_order": LABEL_ORDER,
            "thresholds": thresholds,
            "quality_policy_sha256": sha256_file(quality),
            "development_sha256": sha256(json_bytes(report)).hexdigest(),
        }
    )
    publish_artifact(
        output,
        {
            "frozen.json": frozen,
            "development.json": json_bytes(report),
            "threshold_tuning.json": json_bytes(calculate_metrics(tuning, thresholds)),
        },
    )
    return sha256(frozen).hexdigest()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("predict-validation", "final"):
        command = actions.add_parser(name)
        command.add_argument("--cache", type=Path, required=True)
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "final":
            command.add_argument("--frozen", type=Path, required=True)
            command.add_argument("--package", type=Path, required=True)
            command.add_argument("--package-sha256", required=True)
            command.add_argument(
                "--run-final-evaluation", action="store_true", required=True
            )
    select = actions.add_parser("compare")
    select.add_argument("--predictions", type=Path, nargs="+", required=True)
    select.add_argument("--quality-policy", type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)
    select.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    configure_logging()
    if args.action == "compare":
        result = compare(
            args.predictions, args.output, seed=args.seed, quality=args.quality_policy
        )
        print(json.dumps({"frozen_sha256": result}))
        return
    cache = load_cache(args.cache)
    if args.action == "predict-validation":
        predictions, metadata = predict(cache, args.run, "validation")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as handle:
            np.savez_compressed(
                handle, **vars(predictions), metadata=json.dumps(metadata)
            )
        return
    run = json.loads((args.run / "run.json").read_bytes())
    frozen = json.loads(args.frozen.read_bytes())
    thresholds = tuple(frozen["thresholds"])
    if (
        frozen["version"] != 1
        or tuple(frozen["class_order"]) != LABEL_ORDER
        or len(thresholds) != len(LABEL_ORDER)
        or not all(0 <= t <= 1 for t in thresholds)
        or any(
            frozen[k] != run[k] for k in ("run_id", "checkpoint_sha256", "cache_sha256")
        )
    ):
        raise ValueError(
            "Final evaluation requires the matching frozen model and thresholds"
        )
    package = load_package(args.package, args.package_sha256)
    if (
        package.frozen_sha256 != sha256_file(args.frozen)
        or package.thresholds != thresholds
    ):
        raise ValueError(
            "Final evaluation requires the matching frozen serving package"
        )
    predictions, provenance = predict(cache, args.run, "test")
    publish_artifact(
        args.output,
        {
            "final.json": json_bytes(
                {
                    **provenance,
                    "frozen_sha256": sha256_file(args.frozen),
                    "package_sha256": package.digest,
                    "metrics": calculate_metrics(predictions, thresholds),
                }
            )
        },
    )
