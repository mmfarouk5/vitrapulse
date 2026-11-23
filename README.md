# VitraPulse

VitraPulse is a Python package for a clinician-reviewed 12-lead ECG workflow.

## Local setup and checks

With Git and uv installed, run these commands from the repository root. uv uses
the Python 3.13 version in `.python-version` and installs the package and its
development tools from `uv.lock`.

```sh
uv sync --locked
uv run pre-commit install
uv run pytest
uv run pre-commit run --all-files
```

The Git hook applies Ruff lint fixes and then formats staged Python files and
notebooks. Review and stage any edits before committing. CI runs the same
locked sync, tests and all-files hook check using a synthetic logging fixture.

## Application logging

Call `configure_logging()` at startup. Use a logger under `vitrapulse` and pass
the request or run ID in `extra`. Each event writes one JSON line to stdout
with a UTC timestamp. Events without a correlation ID use JSON `null`.

```python
import logging

from vitrapulse.logging import configure_logging

configure_logging()
logger = logging.getLogger("vitrapulse.example")
logger.info("Checks completed", extra={"correlation_id": "example-01"})
```

Use aggregate counts and operational messages. Keep patient details, waveform
values, individual scores, clinical notes and credentials out of log messages.

## Audit the PTB-XL 1.0.3 metadata

Point `--dataset-root` at the directory containing `ptbxl_database.csv` and
`scp_statements.csv`. For a local copy under `data/raw`, run

```sh
uv run python -m vitrapulse.ptbxl --dataset-root data/raw
```

On Kaggle, pass the directory containing those two tables in the mounted
`prinintya/ptbxl-103` dataset. The JSON output records the release, both CSV
SHA-256 checksums, and the ECG, patient and split counts. The audit expects
21,799 ECGs from 18,869 patients, with 17,418 ECGs in training (folds 1–8),
2,183 in validation (fold 9) and 2,198 in test (fold 10). It exits with an
error if the counts differ or a patient appears in multiple splits.

In Python, `vitrapulse.ptbxl.read_metadata(dataset_root)` returns the records
keyed by integer ECG ID and the statement dictionary keyed by SCP code. Each
record keeps the original SCP annotations and both relative WFDB paths.
The reader checks that each path identifies the row’s ECG at the specified
rate. Only the two CSVs are needed for this check.

## Build and audit the diagnostic labels (T03)

Run the version 1 mapper on the same two release tables.

```sh
uv run python -m vitrapulse.label_audit --dataset-root data/raw
```

The command checks the full-release counts and dictionary SHA-256, prints an
aggregate JSON report, and writes one row per ECG to
`data/processed/ptbxl-1.0.3/t03-labels-v1.jsonl`. Use `--audit-index PATH`
to choose the output file. Unknown codes, dictionary changes or count
mismatches require review and return a nonzero exit status. A failed audit
preserves the last successful index.

Each row keeps the source codes and likelihoods, listed targets, labels, mask,
overlap flag, exclusion reason, split and mapping version. The seven positions
are `NORM`, `MI`, `ISCHEMIA`, `STTC`, `BBB`, `OTHER_CD`, `HYP`.
A positive likelihood on any supporting diagnostic statement makes the target
positive. Zero-only evidence masks that target. On a retained ECG, an unlisted
target has label 0 and mask 1. A row with no mapped diagnosis or only zero
likelihoods for mapped diagnoses has an all-zero mask. Mask 0 excludes that
entry from loss and metrics. The overlap flag counts a listed `NORM` alongside
another mapped target even when its likelihood is unknown.

For package callers, build the code lookup once with
`vitrapulse.labels.statement_targets(metadata.statements)`, then pass it and
each record's annotations to `map_labels(record.scp_codes, targets)`.
