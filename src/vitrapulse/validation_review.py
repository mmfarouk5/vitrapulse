"""Build a private doctor review packet from the frozen bundle and validation ECGs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from vitrapulse.bundle import load_bundle
from vitrapulse.evaluation import predict
from vitrapulse.labels import LABEL_ORDER
from vitrapulse.model import ECGDataset


def review_packet(directory: Path, bundle: Path) -> dict:
    dataset = ECGDataset(directory, "validation")
    model, meta = load_bundle(bundle)
    if dataset.dataset_version != meta["dataset_version"]:
        raise ValueError("Bundle and validation dataset versions differ")
    predictions = predict(model, dataset)
    counts = defaultdict(lambda: dict(tp=0, tn=0, fp=0, fn=0))
    cases = defaultdict(list)
    for i, row in enumerate(dataset.rows):
        flags = sorted({flag["reason"] for flag in row["quality_flags"]})
        for j, label in enumerate(LABEL_ORDER):
            if not predictions.masks[i, j]:
                continue
            positive = predictions.scores[i, j] >= meta["thresholds"][j]
            actual = bool(predictions.labels[i, j])
            outcome = (
                ("tp" if positive else "fn") if actual else ("fp" if positive else "tn")
            )
            for group in ["all", *(flags or ["unflagged"])]:
                counts[label, group][outcome] += 1
            for category in [
                outcome,
                *flags,
                *(["norm_overlap"] if row["norm_overlap"] else []),
            ]:
                examples = cases[label, category]
                if len(examples) < 2:
                    examples.append(
                        dict(ecg_id=row["ecg_id"], outcome=outcome, flags=flags)
                    )
    return {
        "split": dataset.split,
        "run_id": meta["run_id"],
        "dataset_version": dataset.dataset_version,
        "thresholds": meta["thresholds"],
        "counts": [dict(label=k, quality=q, **v) for (k, q), v in counts.items()],
        "cases": [dict(label=k, category=c, examples=v) for (k, c), v in cases.items()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    packet = review_packet(args.dataset, args.bundle)
    args.output.write_text(json.dumps(packet, indent=2) + "\n")


if __name__ == "__main__":
    main()
