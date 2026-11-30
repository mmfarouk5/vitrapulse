"""Build and validate PTB-XL age and sex features for an existing waveform index."""

import argparse
import csv
import hashlib
import json
import logging
import math
import re
import statistics
from pathlib import Path
from tempfile import NamedTemporaryFile

from vitrapulse.logging import configure_logging
from vitrapulse.preprocess import INDEX, MANIFEST, dataset_version
from vitrapulse.ptbxl import DATABASE, DEMOGRAPHIC_AGE_CAP, read_demographics

VERSION = "ptbxl-age-sex-v1"
FILENAME = f"{VERSION}.json"
FEATURE_ORDER = ("age_z", "sex")


def build_demographics(csv_path: Path, dataset: Path, output: Path) -> dict:
    manifest = json.loads((dataset / MANIFEST).read_text())
    source, source_sha = read_demographics(csv_path)
    if source_sha != manifest["csv_sha256"][DATABASE]:
        raise ValueError("PTB-XL metadata CSV differs from the prepared dataset source")
    index = (dataset / INDEX).read_bytes()
    if hashlib.sha256(index).hexdigest() != manifest["sha256"][INDEX]:
        raise ValueError("Prepared ECG index checksum differs from its manifest")

    records = []
    seen = set()
    for line in index.splitlines():
        row = json.loads(line)
        if not row["supervised_eligible"]:
            continue
        ecg_id = row["ecg_id"]
        if ecg_id in seen or ecg_id not in source:
            raise ValueError("Prepared ECG index has a duplicate or unmatched ECG ID")
        seen.add(ecg_id)
        fold, age, sex = source[ecg_id]
        if fold != row["strat_fold"]:
            raise ValueError("PTB-XL metadata fold differs from the prepared ECG index")
        records.append([ecg_id, age, sex])

    document = {
        "version": VERSION,
        "dataset_version": dataset_version(manifest),
        "source_csv_sha256": source_sha,
        "records": records,
    }
    encoded = (
        json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        staged = Path(stream.name)
    try:
        with staged.open("wb") as stream:
            stream.write(encoded)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    return {
        "version": VERSION,
        "dataset_version": document["dataset_version"],
        "metadata_sha256": hashlib.sha256(encoded).hexdigest(),
        "records": len(records),
    }


def load_demographics(
    path: Path, manifest: dict
) -> tuple[dict[int, tuple[int, int]], str]:
    encoded = path.read_bytes()
    document = json.loads(encoded)
    if (
        document.get("version") != VERSION
        or document.get("dataset_version") != dataset_version(manifest)
        or document.get("source_csv_sha256") != manifest["csv_sha256"][DATABASE]
    ):
        raise ValueError(
            "Demographic file differs from the prepared dataset or version"
        )
    records = {}
    for ecg_id, age, sex in document["records"]:
        if (
            type(ecg_id) is not int
            or ecg_id in records
            or type(age) is not int
            or not 0 <= age <= DEMOGRAPHIC_AGE_CAP
            or type(sex) is not int
            or sex not in (0, 1)
        ):
            raise ValueError("Invalid or duplicate demographic row")
        records[ecg_id] = (age, sex)
    return records, hashlib.sha256(encoded).hexdigest()


def fit_age(ages: list[int], checksum: str) -> dict:
    settings = {
        "version": VERSION,
        "feature_order": list(FEATURE_ORDER),
        "age_cap": DEMOGRAPHIC_AGE_CAP,
        "age_mean": float(statistics.mean(ages)),
        "age_std": statistics.pstdev(ages) or 1.0,
        "metadata_sha256": checksum,
    }
    validate_transform(settings)
    return settings


def validate_transform(settings: dict) -> None:
    if (
        not isinstance(settings, dict)
        or settings.get("version") != VERSION
        or settings.get("feature_order") != list(FEATURE_ORDER)
        or settings.get("age_cap") != DEMOGRAPHIC_AGE_CAP
        or not all(
            type(settings.get(key)) in (int, float) and math.isfinite(settings[key])
            for key in ("age_mean", "age_std")
        )
        or not 0 <= settings["age_mean"] <= DEMOGRAPHIC_AGE_CAP
        or settings["age_std"] <= 0
        or not isinstance(settings.get("metadata_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", settings["metadata_sha256"])
    ):
        raise ValueError("Invalid demographic feature settings")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = build_demographics(args.metadata_csv, args.dataset, args.output)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    configure_logging()
    logging.getLogger("vitrapulse.demographics").info(
        "Prepared %d ECG demographics version=%s dataset=%s sha256=%s",
        summary["records"],
        summary["version"],
        summary["dataset_version"],
        summary["metadata_sha256"],
    )


if __name__ == "__main__":
    main()
