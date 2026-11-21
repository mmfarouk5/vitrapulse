# VP-02 seven ECG label rules

**Decision status** Candidate `vp-7label-v1`. Baseline training requires clinical and data lead sign-off on this mapping, the examples, and the unresolved-case policy.

[Notion task](https://app.notion.com/p/41db4bc69659810eb1a5f1c41c1855d5) · [Approved system design](https://chatgpt.com/library?file_id=libfile_c279a54d91ac81919ff2ae654a07b7d9&account_id=personal) · [PhysioNet PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)

## Versioned mapping

The [packaged CSV](../../src/vitrapulse/labels/label_mapping_v1.csv) assigns each of the 44 diagnostic statements in the PTB-XL v1.0.3 statement dictionary to one target. It carries forward the mapping from commit `8882ae6`. The table order is also the target and mask order. PTB-XL supplies the diagnostic classes and subclasses. VitraPulse defines the seven research targets.

| Target | Diagnostic class and subclass | Example code |
| --- | --- | --- |
| NORM | NORM | `NORM` |
| MI | MI, including the injury statements assigned to MI by PTB-XL | `IMI` |
| ISCHEMIA | STTC with subclass `ISC_`, `ISCA` or `ISCI` | `ISCAL` |
| STTC | Remaining STTC subclasses | `NDT` |
| BBB | CD with subclass `IRBBB`, `CRBBB`, `ILBBB` or `CLBBB` | `CRBBB` |
| OTHER_CD | Remaining CD subclasses | `1AVB` |
| HYP | HYP | `LVH` |

## Candidate annotation policy

- A mapped statement with likelihood in `(0, 100]` supplies a positive target. A zero likelihood masks its target unless another statement supplies a positive for that target. The likelihood policy requires owner approval.
- For a retained record, a target without positive or zero-likelihood evidence is a known negative under this research policy. Confirm this treatment of unannotated targets with the clinical and data leads.
- Abnormal targets can co-occur. In a `NORM` and abnormal-positive conflict, preserve the abnormal targets, mask `NORM`, and record the conflict.
- Record recognized form-only and rhythm-only codes for audit. Exclude empty annotations and records with no positive diagnostic target from the candidate labeled cohort and retain a reason. Unknown SCP codes, invalid likelihoods, and incomplete or inconsistent mappings fail validation.
- Use the mask to exclude unknown cells from loss and metrics. Count positives, negatives and unknowns per class and split in the dataset work.

## Synthetic review cases

The columns use `NORM, MI, ISCHEMIA, STTC, BBB, OTHER_CD, HYP`. A mask bit of `1` denotes a known target. A value of `0` with mask `0` is the stored placeholder for an unknown.

| SCP annotations | Values | Known mask | Expected handling |
| --- | --- | --- | --- |
| `{"NORM": 100}` | `1000000` | `1111111` | NORM is positive and the remaining six labels are known negatives. |
| `{"ISCAL": 100}` | `0010000` | `1111111` | The ischemia-specific code supplies ISCHEMIA alone. STTC is a known negative. |
| `{"ISCAL": 100, "NDT": 50}` | `0011000` | `1111111` | Separate codes support ISCHEMIA and STTC. |
| `{"IMI": 100, "NDT": 0}` | `0100000` | `1110111` | MI is positive and STTC is unknown. |
| `{"NDT": 0, "NST_": 50}` | `0001000` | `1111111` | The positive STTC statement resolves the zero-likelihood STTC statement. |
| `{"NORM": 100, "IMI": 80}` | `0100000` | `0111111` | Retain MI, mask NORM and record a conflict. |
| `{"CRBBB": 100, "1AVB": 100, "LVH": 100}` | `0000111` | `1111111` | Retain all three supported abnormal targets. |
| `{"NDT": 0, "SR": 0}` | `0000000` | `0000000` | Audit SR and exclude for absence of a positive diagnosis. |
| `{}` | `0000000` | `0000000` | Exclude with the empty-annotation reason. |
| `{"UNRECOGNIZED": 100}` | — | — | Fail validation and review the unknown code against the pinned dictionary. |

## Verify

Run `uv run --locked pytest tests/test_labels.py` from the repository root. Expect the packaged table and synthetic cases to pass, including rejection of unmapped diagnostic codes and invalid inputs. For an upstream cross-check, place the PhysioNet v1.0.3 `scp_statements.csv` under the ignored `data/raw/` directory, verify its published checksum, and run:

```bash
uv run --locked python -c 'from pathlib import Path; from vitrapulse.labels.mapping import load_mapping, load_scp_statements, validate_mapping; print(len(validate_mapping(load_mapping(), load_scp_statements(Path("data/raw/scp_statements.csv")))))'
```

Expected output is `44`.

## Approvals

| Owner | Decision to record | Status |
| --- | --- | --- |
| Clinical lead | Approve the class boundaries, positive and negative examples, and handling of unknown likelihoods and NORM conflicts. | Pending |
| Data lead | Approve the pinned mapping, treatment of absent annotations, data exclusions, audit fields, and handling of unrecognized statements. | Pending |

Both owners record their name, date, mapping version and decision link before baseline training.
