# PTB-XL seven-label mapping, version 1

This document records the rationale for the VitraPulse `vp-7label-v1` target
mapping. The executable, versioned source of truth is
`src/vitrapulse/data/label_mapping_v1.csv`.

## Dataset pin

- Dataset: PTB-XL 1.0.3
- Canonical source: <https://physionet.org/content/ptb-xl/1.0.3/>
- DOI: `10.13026/kfzx-aw45`
- License: CC BY 4.0
- Target order: `NORM, MI, ISCHEMIA, STTC, BBB, OTHER_CD, HYP`

The pipeline verifies the upstream metadata, changelog, and license against the
official `SHA256SUMS.txt` before constructing targets.

## Mapping rules and rationale

| Target | PTB-XL metadata rule | Rationale |
| --- | --- | --- |
| `NORM` | `diagnostic_class == NORM` | Preserve the official normal diagnostic superclass. |
| `MI` | `diagnostic_class == MI` | Preserve the official myocardial-infarction superclass, including injury statements assigned to it by PTB-XL. |
| `ISCHEMIA` | `diagnostic_class == STTC` and subclass in `ISC_`, `ISCA`, `ISCI` | Project-defined split of explicitly ischemic ST-T subclasses. |
| `STTC` | Remaining `diagnostic_class == STTC` statements | Preserve non-ischemic and non-specific ST-T diagnostic statements. |
| `BBB` | CD subclasses `IRBBB`, `CRBBB`, `ILBBB`, `CLBBB` | Project-defined split for explicit right/left bundle branch block statements. |
| `OTHER_CD` | Remaining `diagnostic_class == CD` statements | Preserve conduction diagnoses not assigned to `BBB`. |
| `HYP` | `diagnostic_class == HYP` | Preserve the official hypertrophy superclass. |

Every PTB-XL diagnostic code must map exactly once. Mapping validation fails if
a code is missing, duplicated, unknown, non-diagnostic, or no longer matches
its pinned class/subclass metadata.

## Annotation policies

- A mapped diagnostic likelihood greater than zero is positive.
- A likelihood of zero means the affected target is unknown and masked unless
  another positive source code supports that same target. It is never silently
  converted to a negative label.
- Known rhythm and form statements are retained for audit counts but ignored by
  the diagnostic target constructor.
- Unknown SCP codes fail the run. Empty annotations and records without a
  positive seven-label diagnosis are explicitly excluded and counted.
- When `NORM` co-occurs with an abnormal positive target, abnormal diagnoses
  are preserved and `NORM` is masked. The record and conflict remain visible in
  aggregate evidence.
- Co-occurring abnormal diagnoses are preserved as multi-label positives.

## Clinical review gate

PTB-XL officially proposes five diagnostic superclasses. `ISCHEMIA`, `BBB`,
and `OTHER_CD` are VitraPulse groupings derived from the supplied diagnostic
class/subclass metadata, not an official taxonomy. The mapping and NORM
conflict policy require clinical review before clinical use or model promotion.
This dependency remains open even when the software checks pass.
