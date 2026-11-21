"""Candidate research targets for the PTB-XL label review."""

from collections.abc import Mapping
from dataclasses import dataclass

from vitrapulse.labels.mapping import LABEL_ORDER, ScpStatement


@dataclass(frozen=True, slots=True)
class TargetResult:
    """Values, known-label mask, and decisions to retain for dataset audit."""

    values: tuple[int, ...]
    mask: tuple[bool, ...]
    ignored_non_diagnostic_codes: tuple[str, ...]
    unknown_likelihood_codes: tuple[str, ...]
    norm_conflict: bool
    exclusion_reason: str | None


def construct_target(
    annotations: Mapping[str, float],
    *,
    statements: Mapping[str, ScpStatement],
    mapping: Mapping[str, str],
) -> TargetResult:
    """Apply the candidate policy using a validated diagnostic mapping."""
    positives: set[str] = set()
    unknown_labels: set[str] = set()
    ignored_codes: list[str] = []
    unknown_codes: list[str] = []

    for code in sorted(annotations):
        likelihood = annotations[code]
        if isinstance(likelihood, bool) or not 0 <= likelihood <= 100:
            raise ValueError(f"Likelihood for {code} must be 0..100")
        statement = statements.get(code)
        if statement is None:
            raise ValueError(f"Unknown SCP annotation code: {code}")
        if not statement.diagnostic:
            ignored_codes.append(code)
            continue

        target_label = mapping.get(code)
        if target_label not in LABEL_ORDER:
            raise ValueError(
                f"Diagnostic SCP code {code} is not covered by the mapping"
            )

        if likelihood > 0:
            positives.add(target_label)
        else:
            unknown_labels.add(target_label)
            unknown_codes.append(code)

    norm_conflict = "NORM" in positives and len(positives) > 1
    if norm_conflict:
        positives.remove("NORM")
        unknown_labels.add("NORM")

    exclusion_reason = None
    if not annotations:
        exclusion_reason = "empty_annotations"
    elif not positives:
        exclusion_reason = "no_positive_diagnostic_label"

    return TargetResult(
        values=tuple(int(label in positives) for label in LABEL_ORDER),
        mask=tuple(
            exclusion_reason is None
            and (label in positives or label not in unknown_labels)
            for label in LABEL_ORDER
        ),
        ignored_non_diagnostic_codes=tuple(ignored_codes),
        unknown_likelihood_codes=tuple(unknown_codes),
        norm_conflict=norm_conflict,
        exclusion_reason=exclusion_reason,
    )
