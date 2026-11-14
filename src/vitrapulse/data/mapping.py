"""Load and validate the versioned seven-label PTB-XL mapping."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from vitrapulse.data.constants import LABEL_ORDER
from vitrapulse.data.errors import MappingValidationError


@dataclass(frozen=True, slots=True)
class ScpStatement:
    """Relevant fields from one PTB-XL SCP statement definition."""

    code: str
    description: str
    diagnostic: bool
    diagnostic_class: str
    diagnostic_subclass: str


@dataclass(frozen=True, slots=True)
class MappingEntry:
    """One clinically reviewable source-code-to-target mapping."""

    source_code: str
    target_label: str
    diagnostic_class: str
    diagnostic_subclass: str


def _is_true_flag(value: str) -> bool:
    return value.strip() in {"1", "1.0", "true", "True"}


def load_scp_statements(path: Path) -> dict[str, ScpStatement]:
    """Load the PTB-XL statement dictionary and reject duplicate codes."""
    statements: dict[str, ScpStatement] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            code = (row.get("") or row.get("source_code") or "").strip()
            if not code:
                raise MappingValidationError("SCP statement row has no source code")
            if code in statements:
                raise MappingValidationError(f"Duplicate SCP statement code: {code}")
            statements[code] = ScpStatement(
                code=code,
                description=row.get("description", "").strip(),
                diagnostic=_is_true_flag(row.get("diagnostic", "")),
                diagnostic_class=row.get("diagnostic_class", "").strip(),
                diagnostic_subclass=row.get("diagnostic_subclass", "").strip(),
            )
    if not statements:
        raise MappingValidationError(f"No SCP statements found in {path}")
    return statements


def default_mapping_path() -> Path:
    """Return the packaged mapping table path."""
    return Path(str(files("vitrapulse.data").joinpath("label_mapping_v1.csv")))


def load_mapping(path: Path | None = None) -> tuple[MappingEntry, ...]:
    """Load the pinned mapping table in deterministic row order."""
    mapping_path = path or default_mapping_path()
    entries: list[MappingEntry] = []
    with mapping_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            entries.append(
                MappingEntry(
                    source_code=row["source_code"].strip(),
                    target_label=row["target_label"].strip(),
                    diagnostic_class=row["diagnostic_class"].strip(),
                    diagnostic_subclass=row["diagnostic_subclass"].strip(),
                )
            )
    if not entries:
        raise MappingValidationError(f"No mapping entries found in {mapping_path}")
    return tuple(entries)


def validate_mapping(
    entries: tuple[MappingEntry, ...],
    statements: dict[str, ScpStatement],
) -> dict[str, str]:
    """Validate total, exclusive coverage of PTB-XL diagnostic statements."""
    mapping: dict[str, str] = {}
    seen_labels: list[str] = []
    for entry in entries:
        if entry.target_label not in LABEL_ORDER:
            raise MappingValidationError(
                f"Unknown target label {entry.target_label!r} for {entry.source_code}"
            )
        if entry.target_label not in seen_labels:
            seen_labels.append(entry.target_label)
        if entry.source_code in mapping:
            raise MappingValidationError(
                f"Diagnostic code mapped more than once: {entry.source_code}"
            )
        statement = statements.get(entry.source_code)
        if statement is None:
            raise MappingValidationError(
                f"Mapping contains unknown source code: {entry.source_code}"
            )
        if not statement.diagnostic:
            raise MappingValidationError(
                f"Mapping contains non-diagnostic code: {entry.source_code}"
            )
        if (
            statement.diagnostic_class != entry.diagnostic_class
            or statement.diagnostic_subclass != entry.diagnostic_subclass
        ):
            raise MappingValidationError(
                "Metadata mismatch for "
                f"{entry.source_code}: expected "
                f"{entry.diagnostic_class}/{entry.diagnostic_subclass}, got "
                f"{statement.diagnostic_class}/{statement.diagnostic_subclass}"
            )
        mapping[entry.source_code] = entry.target_label

    if tuple(seen_labels) != LABEL_ORDER:
        raise MappingValidationError(
            f"Mapping target order must be {LABEL_ORDER}, got {tuple(seen_labels)}"
        )

    diagnostic_codes = {
        code for code, statement in statements.items() if statement.diagnostic
    }
    missing = diagnostic_codes - mapping.keys()
    extra = mapping.keys() - diagnostic_codes
    if missing or extra:
        raise MappingValidationError(
            "Mapping must cover every diagnostic code exactly once; "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    return mapping
