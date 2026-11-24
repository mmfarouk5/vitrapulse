"""PTB-XL diagnostic label and mask policy, shared by audit and preprocessing."""

import ast
from dataclasses import dataclass

MAPPING_VERSION = "v1"
LABEL_ORDER = ("NORM", "MI", "ISCHEMIA", "STTC", "BBB", "OTHER_CD", "HYP")


@dataclass(frozen=True)
class ECGLabels:
    labels: tuple[int, ...]
    mask: tuple[int, ...]
    source_codes: dict[str, float]
    listed_targets: tuple[str, ...]
    unknown_codes: tuple[str, ...]
    norm_overlap: bool
    exclusion_reason: str | None


def statement_targets(statements: dict[str, dict[str, str]]) -> dict[str, str | None]:
    """Index every dictionary code so non-diagnostic and unknown codes stay distinct."""
    targets: dict[str, str | None] = {}
    for code, row in statements.items():
        if float(row["diagnostic"] or 0) != 1:
            targets[code] = None
            continue
        group = row["diagnostic_class"]
        subclass = row["diagnostic_subclass"]
        if group == "STTC":
            target = "ISCHEMIA" if subclass in {"ISC_", "ISCA", "ISCI"} else "STTC"
        elif group == "CD":
            target = (
                "BBB"
                if subclass in {"IRBBB", "CRBBB", "ILBBB", "CLBBB"}
                else "OTHER_CD"
            )
        elif group in {"NORM", "MI", "HYP"}:
            target = group
        else:
            raise ValueError(
                f"Review diagnostic class {group!r} for statement {code!r}"
            )
        targets[code] = target
    return targets


def map_labels(scp_codes: str, targets: dict[str, str | None]) -> ECGLabels:
    """Map one T02 record's SCP annotations into binary vectors in LABEL_ORDER."""
    try:
        source = ast.literal_eval(scp_codes)
    except (ValueError, SyntaxError) as error:
        raise ValueError("Invalid scp_codes dictionary") from error
    if not isinstance(source, dict):
        raise ValueError("Expected a dictionary of scp_codes")

    # Zero likelihood means the statement was listed with unknown confidence.
    # Several statements may support the same output, so combine before masking.
    strongest: dict[str, float] = {}
    for code, likelihood in source.items():
        if not isinstance(code, str) or not code:
            raise ValueError("Expected a nonempty SCP code")
        if type(likelihood) not in (int, float) or not 0 <= likelihood <= 100:
            raise ValueError(f"Invalid likelihood for SCP code {code!r}")
        target = targets.get(code)
        if target is not None:
            strongest[target] = max(strongest.get(target, 0), likelihood)

    listed = tuple(target for target in LABEL_ORDER if target in strongest)
    labels = tuple(int(strongest.get(target, 0) > 0) for target in LABEL_ORDER)
    if any(labels):
        reason = None
        mask = tuple(
            int(target not in strongest or strongest[target] > 0)
            for target in LABEL_ORDER
        )
    else:
        reason = "only_unknown_likelihood" if listed else "no_mapped_diagnosis"
        mask = (0,) * len(LABEL_ORDER)
    return ECGLabels(
        labels=labels,
        mask=mask,
        source_codes=source,
        listed_targets=listed,
        unknown_codes=tuple(sorted(source.keys() - targets.keys())),
        norm_overlap="NORM" in listed and len(listed) > 1,
        exclusion_reason=reason,
    )
