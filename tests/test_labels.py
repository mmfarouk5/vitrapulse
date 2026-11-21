from dataclasses import replace

import pytest

from vitrapulse.labels import construct_target
from vitrapulse.labels.mapping import (
    DATASET_VERSION,
    LABEL_ORDER,
    MAPPING_VERSION,
    MappingValidationError,
    ScpStatement,
    load_mapping,
    validate_mapping,
)


@pytest.fixture
def statement_catalog() -> dict[str, ScpStatement]:
    statements = {
        row.source_code: ScpStatement(
            row.source_code,
            row.source_code,
            True,
            row.diagnostic_class,
            row.diagnostic_subclass,
        )
        for row in load_mapping()
    }
    statements["SR"] = ScpStatement("SR", "sinus rhythm", False, "", "")
    return statements


def test_packaged_mapping_contract(statement_catalog: dict[str, ScpStatement]) -> None:
    entries = load_mapping()
    mapping = validate_mapping(entries, statement_catalog)

    assert DATASET_VERSION == "1.0.3"
    assert MAPPING_VERSION == "vp-7label-v1"
    assert (
        tuple(dict.fromkeys(mapping.values()))
        == LABEL_ORDER
        == ("NORM", "MI", "ISCHEMIA", "STTC", "BBB", "OTHER_CD", "HYP")
    )
    assert len(mapping) == 44
    assert set(mapping) == set(statement_catalog) - {"SR"}


def test_mapping_rejects_missing_diagnostic_code(
    statement_catalog: dict[str, ScpStatement],
) -> None:
    entries = load_mapping()
    with pytest.raises(MappingValidationError, match="missing=.*LMI"):
        validate_mapping(
            tuple(row for row in entries if row.source_code != "LMI"),
            statement_catalog,
        )


def test_mapping_rejects_metadata_drift(
    statement_catalog: dict[str, ScpStatement],
) -> None:
    statement_catalog["ISCAL"] = replace(
        statement_catalog["ISCAL"], diagnostic_subclass="CHANGED"
    )
    with pytest.raises(MappingValidationError, match="Metadata mismatch for ISCAL"):
        validate_mapping(load_mapping(), statement_catalog)


@pytest.mark.parametrize(
    ("annotations", "values", "mask", "conflict", "exclusion"),
    [
        ({"NORM": 100}, "1000000", "1111111", False, None),
        ({"ISCAL": 100}, "0010000", "1111111", False, None),
        ({"ISCAL": 100, "NDT": 50}, "0011000", "1111111", False, None),
        ({"IMI": 100, "NDT": 0}, "0100000", "1110111", False, None),
        ({"NDT": 0, "NST_": 50}, "0001000", "1111111", False, None),
        ({"NORM": 100, "IMI": 80}, "0100000", "0111111", True, None),
        ({"CRBBB": 100, "1AVB": 100, "LVH": 100}, "0000111", "1111111", False, None),
        (
            {"NDT": 0, "SR": 0},
            "0000000",
            "0000000",
            False,
            "no_positive_diagnostic_label",
        ),
        ({}, "0000000", "0000000", False, "empty_annotations"),
    ],
)
def test_label_review_cases(
    annotations: dict[str, float],
    values: str,
    mask: str,
    conflict: bool,
    exclusion: str | None,
    statement_catalog: dict[str, ScpStatement],
) -> None:
    mapping = validate_mapping(load_mapping(), statement_catalog)
    result = construct_target(
        annotations, statements=statement_catalog, mapping=mapping
    )

    assert result.values == tuple(int(value) for value in values)
    assert result.mask == tuple(bit == "1" for bit in mask)
    assert result.norm_conflict is conflict
    assert result.exclusion_reason == exclusion
    assert result.ignored_non_diagnostic_codes == (
        ("SR",) if "SR" in annotations else ()
    )
    assert result.unknown_likelihood_codes == (
        ("NDT",) if annotations.get("NDT") == 0 else ()
    )


@pytest.mark.parametrize(
    ("annotations", "message"),
    [
        ({"UNRECOGNIZED": 100}, "Unknown SCP annotation code"),
        ({"IMI": -1}, "must be 0..100"),
        ({"IMI": 101}, "must be 0..100"),
        ({"IMI": float("nan")}, "must be 0..100"),
        ({"IMI": True}, "must be 0..100"),
    ],
)
def test_reject_invalid_annotations(
    annotations: dict[str, float],
    message: str,
    statement_catalog: dict[str, ScpStatement],
) -> None:
    mapping = validate_mapping(load_mapping(), statement_catalog)
    with pytest.raises(ValueError, match=message):
        construct_target(annotations, statements=statement_catalog, mapping=mapping)
