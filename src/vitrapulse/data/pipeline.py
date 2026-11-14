"""End-to-end metadata-to-target PTB-XL dataset construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from vitrapulse.data.mapping import (
    MappingEntry,
    ScpStatement,
    default_mapping_path,
    load_mapping,
    load_scp_statements,
    validate_mapping,
)
from vitrapulse.data.provenance import (
    provenance_record,
    sha256_file,
    verify_upstream_files,
)
from vitrapulse.data.records import (
    LabeledRecord,
    PtbxlRecord,
    construct_target,
    load_records,
)
from vitrapulse.data.split import verify_patient_separation


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    """Validated records, targets, mapping, and provenance."""

    records: tuple[PtbxlRecord, ...]
    included: tuple[LabeledRecord, ...]
    excluded: tuple[LabeledRecord, ...]
    statements: dict[str, ScpStatement]
    mapping_entries: tuple[MappingEntry, ...]
    mapping: dict[str, str]
    provenance: dict[str, object]


def build_dataset(
    data_dir: Path,
    *,
    mapping_path: Path | None = None,
    verify_checksums: bool = True,
) -> DatasetBundle:
    """Build the deterministic seven-label metadata dataset."""
    statements = load_scp_statements(data_dir / "scp_statements.csv")
    resolved_mapping_path = mapping_path or default_mapping_path()
    mapping_entries = load_mapping(resolved_mapping_path)
    mapping = validate_mapping(mapping_entries, statements)
    records = load_records(data_dir / "ptbxl_database.csv")
    verify_patient_separation(records)

    included: list[LabeledRecord] = []
    excluded: list[LabeledRecord] = []
    for record in records:
        labeled = LabeledRecord(
            record=record,
            target=construct_target(
                record.annotations,
                statements=statements,
                mapping=mapping,
            ),
        )
        if labeled.target.exclusion_reason is None:
            included.append(labeled)
        else:
            excluded.append(labeled)

    verified_files = verify_upstream_files(data_dir) if verify_checksums else {}
    provenance = provenance_record(
        verified_files=verified_files,
        mapping_sha256=sha256_file(resolved_mapping_path),
    )
    return DatasetBundle(
        records=records,
        included=tuple(included),
        excluded=tuple(excluded),
        statements=statements,
        mapping_entries=mapping_entries,
        mapping=mapping,
        provenance=provenance,
    )
