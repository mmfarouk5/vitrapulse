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
