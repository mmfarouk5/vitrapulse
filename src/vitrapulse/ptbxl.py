"""Read the PTB-XL 1.0.3 metadata and audit the official patient split."""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

RELEASE = "1.0.3"
DATABASE = "ptbxl_database.csv"
STATEMENTS = "scp_statements.csv"
EXPECTED_SPLITS = {"train": 17418, "validation": 2183, "test": 2198}
EXPECTED_PATIENTS = 18869
DEMOGRAPHIC_AGE_CAP = 90


@dataclass(frozen=True)
class ECGRecord:
    ecg_id: int
    patient_id: int
    strat_fold: int
    split: str
    filename_lr: str
    filename_hr: str
    scp_codes: str


@dataclass
class Metadata:
    records: dict[int, ECGRecord]
    statements: dict[str, dict[str, str]]
    csv_sha256: dict[str, str]
    release: str = RELEASE


def _table(path: Path, required: set[str]) -> tuple[csv.DictReader, str]:
    content = path.read_bytes()
    reader = csv.DictReader(
        io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True
    )
    missing = required.difference(reader.fieldnames or ())
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    if len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError(f"{path.name} has duplicate column names")
    return reader, hashlib.sha256(content).hexdigest()


def _record(row: dict[str, str], line: int) -> ECGRecord:
    location = f"{DATABASE} line {line}"
    if not re.fullmatch(r"[0-9]+", row["ecg_id"] or ""):
        raise ValueError(f"{location}: invalid ecg_id")
    ecg_id = int(row["ecg_id"])
    # Patient identifiers in the release are integral values written as decimals.
    if not re.fullmatch(r"[0-9]+(?:\.0+)?", row["patient_id"] or ""):
        raise ValueError(f"{location}: invalid patient_id")
    patient_id = int(row["patient_id"].partition(".")[0])
    if not re.fullmatch(r"[1-9]|10", row["strat_fold"] or ""):
        raise ValueError(f"{location}: strat_fold must be an integer from 1 to 10")
    fold = int(row["strat_fold"])
    split = {9: "validation", 10: "test"}.get(fold, "train")

    # Both release paths encode the ECG id and its thousand-record directory.
    bucket = ecg_id // 1000 * 1000
    for field, rate, suffix in (("filename_lr", 100, "lr"), ("filename_hr", 500, "hr")):
        if row[field] != f"records{rate}/{bucket:05d}/{ecg_id:05d}_{suffix}":
            raise ValueError(
                f"{location}: {field} does not match the {rate} Hz path for this ecg_id"
            )
    return ECGRecord(
        ecg_id,
        patient_id,
        fold,
        split,
        row["filename_lr"],
        row["filename_hr"],
        row["scp_codes"],
    )


def read_metadata(dataset_root: str | Path) -> Metadata:
    """Index both CSVs under dataset_root, keeping WFDB paths relative to it."""
    root = Path(dataset_root)
    database, database_hash = _table(
        root / DATABASE,
        {
            "ecg_id",
            "patient_id",
            "strat_fold",
            "filename_lr",
            "filename_hr",
            "scp_codes",
        },
    )
    dictionary, dictionary_hash = _table(
        root / STATEMENTS, {"", "diagnostic", "diagnostic_class", "diagnostic_subclass"}
    )
    records = {}
    patient_splits = {}
    for row in database:
        if None in row or None in row.values():
            raise ValueError(
                f"{DATABASE} line {database.line_num}: wrong number of fields"
            )
        record = _record(row, database.line_num)
        if record.ecg_id in records:
            raise ValueError(f"{DATABASE} line {database.line_num}: duplicate ecg_id")
        previous = patient_splits.setdefault(record.patient_id, record.split)
        if previous != record.split:
            raise ValueError(
                f"{DATABASE} line {database.line_num}: patient appears in both {previous} and {record.split}"
            )
        records[record.ecg_id] = record

    statements = {}
    for row in dictionary:
        if None in row or None in row.values():
            raise ValueError(
                f"{STATEMENTS} line {dictionary.line_num}: wrong number of fields"
            )
        code = row.pop("")  # The statement-code column has an empty header in 1.0.3.
        if not code or code in statements:
            raise ValueError(
                f"{STATEMENTS} line {dictionary.line_num}: missing or duplicate statement code"
            )
        statements[code] = row
    if not statements:
        raise ValueError(f"{STATEMENTS} contains no statement codes")
    return Metadata(
        records, statements, {DATABASE: database_hash, STATEMENTS: dictionary_hash}
    )


def read_demographics(path: Path) -> tuple[dict[int, tuple[int, int, int]], str]:
    """Read the official fold, age and recorded sex by ECG ID."""
    rows, checksum = _table(path, {"ecg_id", "strat_fold", "age", "sex"})
    records = {}
    for row in rows:
        location = f"{path.name} line {rows.line_num}"
        if None in row or None in row.values():
            raise ValueError(f"{location}: wrong number of fields")
        if not re.fullmatch(r"[0-9]+", row["ecg_id"]):
            raise ValueError(f"{location}: invalid ecg_id")
        ecg_id = int(row["ecg_id"])
        if ecg_id in records:
            raise ValueError(f"{location}: duplicate ecg_id")
        fold, age, sex = (row[field].strip() for field in ("strat_fold", "age", "sex"))
        if (
            not re.fullmatch(r"[1-9]|10", fold)
            or not re.fullmatch(r"[0-9]+(?:\.0+)?", age)
            or sex not in {"0", "1"}
        ):
            raise ValueError(f"{location}: invalid fold, age or sex")
        years = int(age.partition(".")[0])
        if not (0 <= years <= 89 or 300 <= years <= 399):
            raise ValueError(f"{location}: invalid PTB-XL age")
        records[ecg_id] = (int(fold), min(years, DEMOGRAPHIC_AGE_CAP), int(sex))
    return records, checksum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="directory containing both release CSVs",
    )
    args = parser.parse_args()
    try:
        metadata = read_metadata(args.dataset_root)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
    splits = Counter(record.split for record in metadata.records.values())
    patients = len({record.patient_id for record in metadata.records.values()})
    print(
        json.dumps(
            {
                "release": metadata.release,
                "ecgs": len(metadata.records),
                "patients": patients,
                "ecgs_by_split": splits,
                "statements": len(metadata.statements),
                "csv_sha256": metadata.csv_sha256,
            },
            indent=2,
        )
    )
    if splits != EXPECTED_SPLITS or patients != EXPECTED_PATIENTS:
        parser.exit(
            1,
            f"PTB-XL {RELEASE} expects {EXPECTED_PATIENTS} patients and ECG counts {EXPECTED_SPLITS}\n",
        )


if __name__ == "__main__":
    main()
