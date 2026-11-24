"""Compare the T19 two-epoch experiment with the one-epoch baseline on validation."""

import argparse
import json
from pathlib import Path

from vitrapulse.evaluation import METRICS
from vitrapulse.labels import LABEL_ORDER


def compare(baseline: Path, experiment: Path) -> str:
    runs = [
        json.loads((path / "settings.json").read_text())
        for path in (baseline, experiment)
    ]
    reports = [
        json.loads((path / "validation.json").read_text())
        for path in (baseline, experiment)
    ]
    a, b = runs
    fixed = (
        "seed",
        "batch_size",
        "learning_rate",
        "device",
        "dataset_version",
        "code_revision",
    )
    if (a["epochs"], b["epochs"]) != (1, 2) or any(a[k] != b[k] for k in fixed):
        raise ValueError("Expected matched runs differing only in training epochs")
    if a["run_id"] == b["run_id"] or any(r["split"] != "validation" for r in reports):
        raise ValueError("Expected two distinct validation runs")
    rows = [
        f"Baseline run `{a['run_id']}` and experiment run `{b['run_id']}`. Seed {a['seed']}, revision `{a['code_revision']}`.",
        "",
        "| Target | Metric | Baseline | Two epochs | Change |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for label in (*LABEL_ORDER, "Macro"):
        for metric in METRICS[:2] if label == "Macro" else METRICS:
            if label == "Macro":
                before, after = [r["macro"][metric]["value"] for r in reports]
            else:
                left, right = [r["per_target"][label] for r in reports]
                if any(
                    left[k] != right[k]
                    for k in ("support", "masked", "positives", "negatives")
                ):
                    raise ValueError("Validation support differs")
                before, after = left[metric], right[metric]
            delta = None if before is None or after is None else after - before
            cells = [
                f"{v:.4f}" if v is not None else "undefined" for v in (before, after)
            ]
            change = f"{delta:+.4f}" if delta is not None else "undefined"
            rows.append(f"| {label} | {metric} | {cells[0]} | {cells[1]} | {change} |")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    print(compare(args.baseline, args.experiment))


if __name__ == "__main__":
    main()
