"""Render paired raw and filtered training traces for preprocessing review."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from vitrapulse.data.preprocessing import RATES, PreprocessedDataset, load_preprocessing
from vitrapulse.data.ptbxl import LEAD_ORDER


def review_examples(dataset: PreprocessedDataset) -> dict[str, int]:
    """Select the first retained training example for each quality condition."""
    examples: dict[str, int] = {}
    for ecg_id in dataset.eligible_ids("train", "raw"):
        quality = dataset.quality[str(ecg_id)]
        flags = {flag for by_lead in quality["by_rate"].values() for flag in by_lead}
        if not flags and not quality["source_flags"]:
            examples.setdefault("unflagged", ecg_id)
        for flag in sorted(flags):
            examples.setdefault(flag, ecg_id)
    return examples


def write_review_plot(
    dataset: PreprocessedDataset, ecg_id: int, output: Path, seconds: float = 10.0
) -> None:
    """Overlay raw and filtered mV at both rates with a common scale per lead."""
    if dataset.splits.get(ecg_id) != "train":
        raise ValueError("Review plots use training recordings")
    if not 0 < seconds <= 10:
        raise ValueError("Plot duration must be greater than 0 and at most 10 seconds")

    traces = {
        rate: (
            dataset.waveform(ecg_id, rate, "raw")[:, : max(1, round(seconds * rate))],
            dataset.waveform(ecg_id, rate, "filtered")[
                :, : max(1, round(seconds * rate))
            ],
        )
        for rate in RATES
    }
    figure = Figure(figsize=(13, 14), layout="constrained")
    figure.suptitle(f"PTB-XL ECG {ecg_id:05d} | Raw and filtered waveforms")
    figure.supxlabel("Time (s)")
    figure.supylabel("Amplitude (mV)")
    for index, lead in enumerate(LEAD_ORDER):
        lead_traces = [trace[index] for pair in traces.values() for trace in pair]
        lower = min(float(trace.min()) for trace in lead_traces)
        upper = max(float(trace.max()) for trace in lead_traces)
        margin = max(0.02, (upper - lower) * 0.08)
        for column, rate in enumerate(RATES):
            axis = figure.add_subplot(
                len(LEAD_ORDER), len(RATES), index * len(RATES) + column + 1
            )
            raw, filtered = traces[rate]
            time = np.arange(raw.shape[-1]) / rate
            axis.plot(time, raw[index], color="#314254", lw=0.9, label="Raw")
            axis.plot(
                time,
                filtered[index],
                color="#bd4b25",
                lw=0.85,
                alpha=0.86,
                label="Filtered",
            )
            axis.set(xlim=(0, seconds), ylim=(lower - margin, upper + margin))
            axis.grid(alpha=0.22)
            if column == 0:
                axis.set_ylabel(lead, rotation=0, labelpad=18)
            if index == 0:
                axis.set_title(f"{rate} Hz")
                axis.legend(loc="upper right", fontsize=8, ncols=2)
            if index != len(LEAD_ORDER) - 1:
                axis.tick_params(labelbottom=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--import-manifest", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--preprocessing-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ecg-id", type=int, action="append")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()
    try:
        if args.output_dir.resolve().is_relative_to(args.data_dir.resolve()):
            raise ValueError("Review plots must be outside the raw dataset directory")
        dataset = load_preprocessing(
            args.data_dir, args.import_manifest, args.target_dir, args.preprocessing_dir
        )
        examples = (
            {f"ecg-{ecg_id:05d}": ecg_id for ecg_id in args.ecg_id}
            if args.ecg_id
            else {
                f"{flag}-{ecg_id:05d}": ecg_id
                for flag, ecg_id in review_examples(dataset).items()
            }
        )
        for name, ecg_id in examples.items():
            path = args.output_dir / f"{name}.png"
            write_review_plot(dataset, ecg_id, path, args.seconds)
            print(path)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
