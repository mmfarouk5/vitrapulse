"""Entrypoint shared by the staged T4 script and its offline CPU fixture."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from vitrapulse.demographics import FILENAME
from vitrapulse.experiment import load_experiment
from vitrapulse.models.baseline_cnn import DemographicCNN
from vitrapulse.preprocess import DEFAULT_OUTPUT, INDEX, MANIFEST, SIGNALS
from vitrapulse.ptbxl import DATABASE


def synthetic_release(root: Path) -> None:
    import numpy as np
    import wfdb

    from vitrapulse.signals import LEAD_ORDER

    directory = root / "records100/00000"
    directory.mkdir(parents=True)
    (root / "scp_statements.csv").write_text(
        ",diagnostic,diagnostic_class,diagnostic_subclass\n"
        "NORM,1,NORM,NORM\nMI,1,MI,AMI\n"
    )
    with (root / "ptbxl_database.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "ecg_id",
                "patient_id",
                "strat_fold",
                "filename_lr",
                "filename_hr",
                "scp_codes",
                "age",
                "sex",
            ]
        )
        for ecg_id, fold in enumerate((1, 2, 9, 9, 10, 10), 1):
            stem = f"{ecg_id:05d}_lr"
            code = "MI" if ecg_id % 2 else "NORM"
            writer.writerow(
                [
                    ecg_id,
                    ecg_id,
                    fold,
                    f"records100/00000/{stem}",
                    f"records500/00000/{ecg_id:05d}_hr",
                    str({code: 100}),
                    300 if ecg_id == 1 else 40 + ecg_id,
                    ecg_id % 2,
                ]
            )
            phase = np.arange(1000)[:, None] * (0.024 + 0.001 * ecg_id)
            signal = np.rint(1000 * np.sin(phase + np.arange(12)[None, :] / 20)).astype(
                "int16"
            )
            wfdb.wrsamp(
                stem,
                fs=100,
                units=["mV"] * 12,
                sig_name=list(LEAD_ORDER),
                fmt=["16"] * 12,
                adc_gain=[1000.0] * 12,
                baseline=[0] * 12,
                d_signal=signal,
                write_dir=str(directory),
            )


def commands(
    raw,
    processed,
    output,
    *,
    fixture,
    revision,
    epochs=None,
    config=None,
    preprocess_only=False,
    metadata_csv=None,
    demographics=None,
):
    stages = []
    if raw is not None:
        prep = [
            "-m",
            "vitrapulse.preprocess",
            "--dataset-root",
            str(raw),
            "--output-dir",
            str(processed),
        ]
        if fixture:
            prep.append("--fixture")
        stages.append(prep)
    if preprocess_only:
        return stages
    if demographics is not None:
        stages.append(
            [
                "-m",
                "vitrapulse.demographics",
                "--metadata-csv",
                str(metadata_csv),
                "--dataset",
                str(processed),
                "--output",
                str(demographics),
            ]
        )
    demographic_args = (
        ["--demographics", str(demographics)] if demographics is not None else []
    )
    config_args = ["--config", str(config)] if config is not None else []
    epoch_args = ["--epochs", str(epochs)] if epochs is not None else []
    stages.append(
        [
            "-m",
            "vitrapulse.train",
            "--dataset",
            str(processed),
            "--output",
            str(output),
            "--tracking-directory",
            str(output / "tracking"),
            "--device",
            "cpu" if fixture else "cuda",
            "--code-revision",
            revision,
            *demographic_args,
            *config_args,
            *epoch_args,
        ]
    )
    return stages


def mounted_prepared_dataset(input_root: Path) -> Path:
    datasets = [
        path.parent
        for path in input_root.rglob(MANIFEST)
        if path.is_file()
        and (path.parent / INDEX).is_file()
        and (path.parent / SIGNALS).is_file()
    ]
    if len(datasets) != 1:
        raise ValueError(
            f"Expected one prepared dataset under {input_root}, found {len(datasets)}. "
            f"Attach the Kaggle job output containing {MANIFEST}, {INDEX}, and {SIGNALS}."
        )
    return datasets[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--preprocess-only", action="store_true")
    args = parser.parse_args()
    if (args.epochs is not None and args.epochs < 1) or (
        args.fixture and args.dataset_root
    ):
        parser.error("Choose positive epochs and only one data source")
    if args.preprocess_only and (args.epochs is not None or args.config is not None):
        parser.error("Preprocessing only does not accept epochs or a training config")
    try:
        uses_demographics = (
            load_experiment(args.config).architecture == DemographicCNN.architecture
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as workspace:
        work = Path(workspace)
        raw = None
        if args.fixture:
            raw = work / "fixture"
            synthetic_release(raw)
        elif args.dataset_root:
            raw = args.dataset_root.resolve()
        elif args.preprocess_only:
            databases = sorted(args.input_root.rglob(DATABASE))
            if len(databases) != 1:
                parser.error("Expected one mounted release; specify --dataset-root")
            raw = databases[0].parent
        if args.preprocess_only:
            processed = output / DEFAULT_OUTPUT.name
        elif raw is not None:
            processed = work / "processed"
        else:
            try:
                processed = mounted_prepared_dataset(args.input_root)
            except ValueError as error:
                parser.error(str(error))
        metadata_csv = None
        if uses_demographics:
            if raw is not None:
                metadata_csv = raw / DATABASE
            else:
                databases = list(args.input_root.rglob(DATABASE))
                if len(databases) != 1:
                    parser.error(
                        "Attach one PTB-XL 1.0.3 release for the demographic CSV"
                    )
                metadata_csv = databases[0]
        stages = commands(
            raw,
            processed,
            output,
            fixture=args.fixture,
            revision=args.code_revision,
            epochs=args.epochs,
            config=args.config.resolve() if args.config else None,
            preprocess_only=args.preprocess_only,
            metadata_csv=metadata_csv,
            demographics=work / FILENAME if uses_demographics else None,
        )
        if args.preprocess_only:
            if subprocess.call([sys.executable, *stages[0]]):
                raise SystemExit("Failed job stage: vitrapulse.preprocess")
            return

        tracking_directory = output / "tracking"
        tracking_directory.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        if args.fixture:
            env["OMP_NUM_THREADS"] = "1"
        with (tracking_directory / "train.jsonl").open("w") as log:
            for command in stages:
                # Each child uses the package JSON logger. stderr stays on stderr.
                with subprocess.Popen(
                    [sys.executable, *command],
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                ) as child:
                    for line in child.stdout:
                        event = json.loads(line)
                        print(line, end="", flush=True)
                        log.write(json.dumps(event, allow_nan=False) + "\n")
                        log.flush()
                    if child.wait():
                        raise SystemExit(f"Failed job stage: {command[1]}")


if __name__ == "__main__":
    main()
