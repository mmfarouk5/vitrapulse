"""Build patient-disjoint PTB-XL splits and masked research targets."""

import json
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Final, Literal, TypedDict, cast

from vitrapulse.data.artifacts import json_bytes, publish_artifact
from vitrapulse.data.ptbxl import (
    EcgEntry,
    load_import_manifest,
    verify_source_file,
)
from vitrapulse.labels import construct_target
from vitrapulse.labels.mapping import (
    LABEL_ORDER,
    MAPPING_VERSION,
    MappingEntry,
    load_mapping,
    load_scp_statements,
    validate_mapping,
)

type Split = Literal["train", "validation", "test"]
FOLDS: Final[dict[Split, tuple[int, ...]]] = {
    "train": tuple(range(1, 9)),
    "validation": (9,),
    "test": (10,),
}
_SPLIT_BY_FOLD: Final = {
    fold: split for split, folds in FOLDS.items() for fold in folds
}
TARGET_POLICY_VERSION: Final = 1


class SplitRow(TypedDict):
    ecg_id: int
    patient_id: int
    strat_fold: int
    split: Split


class TargetRow(TypedDict):
    ecg_id: int
    values: list[int]
    mask: list[bool]
    ignored_non_diagnostic_codes: list[str]
    unknown_likelihood_codes: list[str]
    norm_conflict: bool
    exclusion_reason: str | None


class ClassCounts(TypedDict):
    positive: int
    negative: int
    unknown: int


def assign_splits(records: list[EcgEntry]) -> list[SplitRow]:
    """Validate the whole recording cohort before constructing any targets."""
    seen: set[int] = set()
    patient_splits: dict[int, Split] = {}
    rows: list[SplitRow] = []
    if not records:
        raise ValueError("PTB-XL import contains no recordings")
    for record in sorted(records, key=lambda item: item["ecg_id"]):
        ecg_id, patient_id, fold = (
            record["ecg_id"],
            record["patient_id"],
            record["strat_fold"],
        )
        if type(fold) is not int or fold not in _SPLIT_BY_FOLD:
            raise ValueError(f"Invalid official fold for ECG {ecg_id}")
        if ecg_id in seen:
            raise ValueError(f"Duplicate split assignment for ECG {ecg_id}")
        seen.add(ecg_id)
        split = _SPLIT_BY_FOLD[fold]
        if patient_splits.setdefault(patient_id, split) != split:
            raise ValueError(f"Patient appears in multiple splits at ECG {ecg_id}")
        rows.append(
            {
                "ecg_id": ecg_id,
                "patient_id": patient_id,
                "strat_fold": fold,
                "split": split,
            }
        )
    return rows


def class_counts(rows: list[TargetRow]) -> dict[str, ClassCounts]:
    """Count all three target states in contract order."""
    return {
        label: {
            "positive": sum(
                row["mask"][index] and row["values"][index] == 1 for row in rows
            ),
            "negative": sum(
                row["mask"][index] and row["values"][index] == 0 for row in rows
            ),
            "unknown": sum(not row["mask"][index] for row in rows),
        }
        for index, label in enumerate(LABEL_ORDER)
    }


def _mapping_fingerprint(entries: tuple[MappingEntry, ...]) -> str:
    return sha256(json_bytes([asdict(entry) for entry in entries])).hexdigest()


def build_targets(data_dir: Path, import_path: Path, output_dir: Path) -> str:
    """Publish a versioned split manifest, target manifest, and count report."""
    if output_dir.resolve().is_relative_to(data_dir.resolve()):
        raise ValueError("Target artifacts must be outside the raw dataset directory")
    source, import_sha = load_import_manifest(import_path)
    splits = assign_splits(source["records"])
    statements = load_scp_statements(
        verify_source_file(data_dir, source["scp_statements"])
    )
    entries = load_mapping()
    mapping = validate_mapping(entries, statements)
    mapping_sha = _mapping_fingerprint(entries)
    targets: list[TargetRow] = []
    for record in sorted(source["records"], key=lambda row: row["ecg_id"]):
        ecg_id = record["ecg_id"]
        try:
            target = construct_target(
                record["scp_codes"], statements=statements, mapping=mapping
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"ECG {ecg_id}: {error}") from error
        targets.append(
            {
                "ecg_id": ecg_id,
                "values": list(target.values),
                "mask": list(target.mask),
                "ignored_non_diagnostic_codes": list(
                    target.ignored_non_diagnostic_codes
                ),
                "unknown_likelihood_codes": list(target.unknown_likelihood_codes),
                "norm_conflict": target.norm_conflict,
                "exclusion_reason": target.exclusion_reason,
            }
        )

    report = {}
    for split in FOLDS:
        pairs = [
            (row, target)
            for row, target in zip(splits, targets, strict=True)
            if row["split"] == split
        ]
        retained = [target for _, target in pairs if target["exclusion_reason"] is None]
        excluded = [
            target for _, target in pairs if target["exclusion_reason"] is not None
        ]
        report[split] = {
            "recordings": len(pairs),
            "patients": len({row["patient_id"] for row, _ in pairs}),
            "retained": len(retained),
            "norm_conflicts": sum(target["norm_conflict"] for _, target in pairs),
            "exclusions": dict(Counter(row["exclusion_reason"] for row in excluded)),
            "retained_class_counts": class_counts(retained),
            "all_class_counts": class_counts(retained + excluded),
        }
    artifacts = {
        "splits.json": json_bytes(splits),
        "targets.json": json_bytes(targets),
        "class-counts.json": json_bytes({"label_order": LABEL_ORDER, "splits": report}),
    }
    manifest = json_bytes(
        {
            "schema_version": 1,
            "dataset_version": source["dataset_version"],
            "import_sha256": import_sha,
            "mapping_version": MAPPING_VERSION,
            "mapping_sha256": mapping_sha,
            "target_policy_version": TARGET_POLICY_VERSION,
            "label_order": LABEL_ORDER,
            "folds": FOLDS,
            "files": {
                name: sha256(contents).hexdigest()
                for name, contents in artifacts.items()
            },
        }
    )
    publish_artifact(output_dir, {"manifest.json": manifest, **artifacts})
    return sha256(manifest).hexdigest()


def load_targets(
    directory: Path, *, import_sha256: str
) -> tuple[list[SplitRow], list[TargetRow], str]:
    """Verify split and target provenance before passing rows to downstream runs."""
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if (
        manifest["schema_version"] != 1
        or manifest["import_sha256"] != import_sha256
        or manifest["mapping_version"] != MAPPING_VERSION
        or manifest["mapping_sha256"] != _mapping_fingerprint(load_mapping())
        or manifest["target_policy_version"] != TARGET_POLICY_VERSION
        or tuple(manifest["label_order"]) != LABEL_ORDER
    ):
        raise ValueError(
            "Stale or incompatible target artifact; rebuild with the current import and mapping"
        )

    files = {}
    for name in ("splits.json", "targets.json", "class-counts.json"):
        contents = (directory / name).read_bytes()
        if sha256(contents).hexdigest() != manifest["files"][name]:
            raise ValueError(f"Target artifact checksum mismatch for {name}")
        files[name] = contents
    return (
        cast(list[SplitRow], json.loads(files["splits.json"])),
        cast(list[TargetRow], json.loads(files["targets.json"])),
        sha256(manifest_bytes).hexdigest(),
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--import-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        digest = build_targets(args.data_dir, args.import_manifest, args.output_dir)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({"target_manifest_sha256": digest}, sort_keys=True))
