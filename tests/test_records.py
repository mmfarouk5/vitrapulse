import pytest

from vitrapulse.data.constants import LABEL_ORDER
from vitrapulse.data.errors import DatasetValidationError
from vitrapulse.data.mapping import ScpStatement
from vitrapulse.data.records import construct_target, parse_annotations


def statement(code: str, *, diagnostic: bool = True) -> ScpStatement:
    return ScpStatement(
        code=code,
        description=code,
        diagnostic=diagnostic,
        diagnostic_class="TEST" if diagnostic else "",
        diagnostic_subclass="TEST" if diagnostic else "",
    )


@pytest.fixture
def target_contract() -> tuple[dict[str, ScpStatement], dict[str, str]]:
    mapping = {
        "NORM": "NORM",
        "IMI": "MI",
        "ISC_": "ISCHEMIA",
        "NDT": "STTC",
        "CRBBB": "BBB",
        "LAFB": "OTHER_CD",
        "LVH": "HYP",
    }
    statements = {code: statement(code) for code in mapping}
    statements["SR"] = statement("SR", diagnostic=False)
    return statements, mapping


def test_construct_target_preserves_multilabel_overlap_and_order(
    target_contract: tuple[dict[str, ScpStatement], dict[str, str]],
) -> None:
    statements, mapping = target_contract

    target = construct_target(
        {"LVH": 50.0, "IMI": 100.0, "CRBBB": 100.0, "SR": 0.0},
        statements=statements,
        mapping=mapping,
    )

    assert LABEL_ORDER == (
        "NORM",
        "MI",
        "ISCHEMIA",
        "STTC",
        "BBB",
        "OTHER_CD",
        "HYP",
    )
    assert target.values == (0, 1, 0, 0, 1, 0, 1)
    assert target.mask == (True,) * 7
    assert target.ignored_non_diagnostic_codes == ("SR",)
    assert target.exclusion_reason is None


def test_norm_conflict_masks_norm_and_preserves_abnormal_labels(
    target_contract: tuple[dict[str, ScpStatement], dict[str, str]],
) -> None:
    statements, mapping = target_contract

    target = construct_target(
        {"NORM": 100.0, "IMI": 80.0},
        statements=statements,
        mapping=mapping,
    )

    assert target.norm_conflict is True
    assert target.values[:2] == (0, 1)
    assert target.mask[:2] == (False, True)


def test_zero_likelihood_masks_only_affected_label(
    target_contract: tuple[dict[str, ScpStatement], dict[str, str]],
) -> None:
    statements, mapping = target_contract

    target = construct_target(
        {"IMI": 100.0, "NDT": 0.0}, statements=statements, mapping=mapping
    )

    assert target.values[LABEL_ORDER.index("MI")] == 1
    assert target.mask[LABEL_ORDER.index("MI")] is True
    assert target.values[LABEL_ORDER.index("STTC")] == 0
    assert target.mask[LABEL_ORDER.index("STTC")] is False
    assert target.unknown_likelihood_codes == ("NDT",)


def test_positive_evidence_wins_over_unknown_for_same_target(
    target_contract: tuple[dict[str, ScpStatement], dict[str, str]],
) -> None:
    statements, mapping = target_contract
    statements["NST_"] = statement("NST_")
    mapping["NST_"] = "STTC"

    target = construct_target(
        {"NDT": 0.0, "NST_": 50.0}, statements=statements, mapping=mapping
    )

    index = LABEL_ORDER.index("STTC")
    assert target.values[index] == 1
    assert target.mask[index] is True


def test_empty_and_no_positive_targets_are_explicitly_excluded(
    target_contract: tuple[dict[str, ScpStatement], dict[str, str]],
) -> None:
    statements, mapping = target_contract

    empty = construct_target({}, statements=statements, mapping=mapping)
    unknown_only = construct_target(
        {"NDT": 0.0, "SR": 0.0}, statements=statements, mapping=mapping
    )

    assert empty.exclusion_reason == "empty_annotations"
    assert unknown_only.exclusion_reason == "no_positive_diagnostic_label"
    assert not any(empty.mask)
    assert not any(unknown_only.mask)


def test_unknown_annotation_code_fails_closed(
    target_contract: tuple[dict[str, ScpStatement], dict[str, str]],
) -> None:
    statements, mapping = target_contract

    with pytest.raises(DatasetValidationError, match="Unknown SCP"):
        construct_target(
            {"UNRECOGNIZED": 100.0}, statements=statements, mapping=mapping
        )


@pytest.mark.parametrize(
    "raw",
    ["__import__('os').system('echo unsafe')", "['NORM']", "{'NORM': -1}"],
)
def test_annotation_parser_rejects_unsafe_or_invalid_values(raw: str) -> None:
    with pytest.raises(DatasetValidationError):
        parse_annotations(raw, ecg_id=1)
