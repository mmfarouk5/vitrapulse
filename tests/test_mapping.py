from dataclasses import replace

import pytest

from vitrapulse.data.constants import LABEL_ORDER
from vitrapulse.data.errors import MappingValidationError
from vitrapulse.data.mapping import (
    ScpStatement,
    load_mapping,
    validate_mapping,
)


def statements_from_mapping() -> dict[str, ScpStatement]:
    return {
        entry.source_code: ScpStatement(
            code=entry.source_code,
            description=entry.source_code,
            diagnostic=True,
            diagnostic_class=entry.diagnostic_class,
            diagnostic_subclass=entry.diagnostic_subclass,
        )
        for entry in load_mapping()
    }


def test_packaged_mapping_has_exact_order_and_total_coverage() -> None:
    entries = load_mapping()
    statements = statements_from_mapping()

    mapping = validate_mapping(entries, statements)

    observed_order = tuple(dict.fromkeys(entry.target_label for entry in entries))
    assert observed_order == LABEL_ORDER
    assert set(mapping) == set(statements)
    assert len(mapping) == 44


def test_mapping_rejects_non_diagnostic_source_code() -> None:
    entries = load_mapping()
    statements = statements_from_mapping()
    first = entries[0]
    statements[first.source_code] = replace(
        statements[first.source_code], diagnostic=False
    )

    with pytest.raises(MappingValidationError, match="non-diagnostic"):
        validate_mapping(entries, statements)


def test_mapping_rejects_uncovered_diagnostic_code() -> None:
    entries = load_mapping()
    statements = statements_from_mapping()
    statements["NEW_CODE"] = ScpStatement(
        code="NEW_CODE",
        description="new diagnostic code",
        diagnostic=True,
        diagnostic_class="STTC",
        diagnostic_subclass="STTC",
    )

    with pytest.raises(MappingValidationError, match="missing=.*NEW_CODE"):
        validate_mapping(entries, statements)


def test_mapping_rejects_metadata_drift() -> None:
    entries = load_mapping()
    statements = statements_from_mapping()
    first = entries[0]
    statements[first.source_code] = replace(
        statements[first.source_code], diagnostic_subclass="CHANGED"
    )

    with pytest.raises(MappingValidationError, match="Metadata mismatch"):
        validate_mapping(entries, statements)
