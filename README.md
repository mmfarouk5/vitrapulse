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

## Prepare a 100 Hz WFDB recording (T04)

```python
from pathlib import Path

from vitrapulse.ptbxl import read_metadata
from vitrapulse.waveforms import prepare_ptbxl_record

root = Path("data/raw")
record = read_metadata(root).records[1]
result = prepare_ptbxl_record(root, record)
```

`prepare_ptbxl_record` opens the local `.hea` and `.dat` named by
`record.filename_lr`. For a local upload, call
`vitrapulse.signals.prepare_signal(vitrapulse.waveforms.read_wfdb(path))`
with the record stem or the path to either member of the pair.

`result.original` preserves each channel's samples, source name, units, rate
and skew in acquisition order. For an eligible recording, `result.decision`
is `score` and `result.model_input_mv` is a separate float32 array with shape
`[12, 1000]` in I, II, III, aVR, aVL, aVF, V1–V6 order. The conversion
uses the header gain and baseline, then converts V, mV or microvolts to mV.

A readable recording receives `manual_review` and a model input of `None`
for unsupported timing, skew, missing or ambiguous leads, unknown units,
missing calibration, missing samples or a constant lead. Each quality flag names the
reason, affected leads and whether it blocks scoring. The `possible_clipping`
flag is advisory. Five consecutive samples at a nonconstant lead's minimum
or maximum trigger it. A missing pair member raises `FileNotFoundError`.

Run the synthetic acceptance checks and the optional full-release comparison
with the commands below. The release comparison needs the two CSVs and
`records100/`.

```sh
uv run pytest -q tests/test_signals.py
VITRAPULSE_PTBXL_ROOT=data/raw uv run pytest -q -s tests/test_waveform_release.py
```

## Build the 100 Hz preprocessing index (T05)

Use the directory containing both PTB-XL 1.0.3 CSVs and `records100/`.

```sh
uv run python -m vitrapulse.preprocess --dataset-root data/raw
```

The command applies the T03 label policy and T04 signal preparation to every
ECG. It checks the statement dictionary and compares the original and
label-eligible split counts with the EDA totals before publishing under
`data/processed/ptbxl-1.0.3/t05-100hz-v1/`. Use `--output-dir` to choose
another destination.

| File | Contents |
| --- | --- |
| `index.jsonl` | One row per ECG, ordered by ECG ID. Includes patient, fold, split, source WFDB paths, source likelihoods, labels, masks, versions, quality flags and eligibility decisions. |
| `signals.f32` | Packed little-endian float32 samples in mV for every ECG eligible for scoring. Each index row's zero-based `signal_row` locates its `[12, 1000]` array. |
| `manifest.json` | Source and output SHA-256 checksums, signal shape and lead order, label order, and aggregate counts by split and exclusion reason. |

`exclusion_reason` records the label decision. A fully masked ECG can still
have a prepared signal. A waveform decision of `manual_review` or
`unreadable` gives a null signal path and row. Quality flags name affected
leads and indicate whether they block scoring. Select `supervised_eligible`
within the desired split for labeled training or evaluation.

The verified full release produced the following counts.

| Split | Indexed | Label-eligible | Scorable waveforms | Supervised inputs |
| --- | ---: | ---: | ---: | ---: |
| Train | 17,418 | 17,073 | 17,417 | 17,072 |
| Validation | 2,183 | 2,145 | 2,183 | 2,145 |
| Test | 2,198 | 2,157 | 2,198 | 2,157 |

Across the release, 411 ECGs had no mapped diagnosis and 13 had only
unknown likelihoods. One training ECG had a constant lead and required
manual review. All 204 ECGs with advisory clipping flags remained scorable.

A run writes to a temporary sibling directory and publishes the completed
directory with one rename. Repeating the command rebuilds the dataset and
checks it against the published manifest and file hashes. Changed outputs
require a new destination. Progress logs contain aggregate counts and a run ID.

Run the six-ECG synthetic fixture and interruption checks with
`uv run pytest -q tests/test_preprocess.py`. The fixture exercises the same
command with `--fixture --output-dir PATH` and only generates 100 Hz WFDB pairs.

## Run the review workflow (T06–T17)

With Docker running and uv installed, start the interactive demo from the repository root:

```sh
./scripts/run-local
```

Open the printed URL in a regular browser window for the patient and a private
window for the doctor. Sign in using the corresponding demo email and password
printed in the terminal. As the
patient, upload a paired WFDB header and signal file. For example, if PTB-XL is
available locally, select both `data/raw/records100/00000/00008_lr.hea` and
`00008_lr.dat` from the same directory. As the doctor, open the recording,
review it and release a report. Refresh the patient view to see the report.

The launcher pauses scoring when no bundle is available. Doctors can still review
the original waveform and release reports. To enable scoring, put a trained bundle
at `models/bundle.pt` or set `VP_BUNDLE` to its path before starting the launcher.
Ctrl+C stops the worker, API and dedicated Docker services. Run the same command
again to reuse local accounts and recordings. Keep the private files in
`artifacts/local/launcher/` alongside the Docker volumes.
Set `VP_WEB_PORT=8001` before the command if port 8000 is in use.

To invite another doctor, keep the demo running and open a second terminal in
the repository root. The launcher prints the invitation for the email you pass:

```sh
./scripts/run-local invite-doctor doctor@example.com
```

### Manual startup

The local build uses the installed Python package, PostgreSQL 16 and a private
S3-compatible RustFS bucket. Run these commands from the repository root with
Docker Compose and uv installed. Use synthetic recordings and fixture weights
for this milestone.

```sh
uv sync --locked
export VP_LOCAL_PASSWORD="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
. ./scripts/local-env.sh
docker compose up -d --wait
uv run python -m vitrapulse.service init --fixture-bundle
uv run python -m vitrapulse.service invite-doctor doctor@example.com
uv run uvicorn vitrapulse.service.api:create_app --factory --no-access-log --host 127.0.0.1 --port 8000
```

Keep `VP_LOCAL_PASSWORD` for the lifetime of the local volumes. Patients create
an account from the sign-in screen. Doctors choose the Doctor account type and
enter an invitation issued for their email. Each invitation is single-use and
expires after 48 hours. Both roles then sign in with their email and password.
Use separate browser sessions at `http://127.0.0.1:8000` for the two roles.

Patients must select a reviewing doctor before uploading each recording. To mark
a doctor as assigned in the list, use `uv run python -m vitrapulse.service assign PATIENT_UUID DOCTOR_UUID`.
Doctors can check **Hide signed reports** to filter their review queue.
The authenticated `/api/me` response includes the account ID. Existing
token-based accounts can use the token option on the sign-in screen or add an
email and password in **Settings** (or with `uv run python -m vitrapulse.service set-password USER_UUID EMAIL`).

Both workspaces have a **Settings** page to change your name and sign-in email.
Email accounts require the current password to save changes or delete the account.
The updated email is used for the next sign-in; email ownership verification
is not part of this local deployment. Deletion revokes all sessions and access
tokens and removes the profile name and credentials. Clinical records, signed
reports and audit history are retained under the internal account ID. Doctors
must complete open ECG reviews before account deletion and are removed from the
reviewing doctor list after deletion. The launcher does not restore a deleted
demo account when restarted.

Use the theme button in the navigation bar to switch between light and dark mode.
Your browser saves your theme choice across visits. The home page has an animated,
illustrative ECG and an interactive upload/review/report preview without patient data.
Restart the local launcher or run `uv run python -m vitrapulse.service init`
with the configured environment before using settings on an existing database.

Run `uv run python -m vitrapulse.service worker` in another terminal with the
same environment. Add `--once` for one queued job or `--paused` to demonstrate
manual review with scoring paused. The database records private object keys and
checksums, the model bundle digest, clinical access events and signed versions.
A client can reuse its UUID `Idempotency-Key` header to resume an interrupted
upload. A worker crash releases its transaction lock for the next worker.

Run the service and browser acceptance checks against disposable Docker volumes
with these commands. On macOS, tests can use installed Google Chrome. On Linux
install the Playwright browser first.

```sh
uv run playwright install --with-deps chromium
./scripts/test-workflow.sh -q tests/test_review_workflow.py tests/test_account_settings.py tests/test_browser.py
```

The script starts a fresh database and object store on ephemeral loopback ports,
runs the tests and removes its own containers and volumes. For the local demo,
`docker compose down` stops the services and keeps the data.

Patient uploads accept paired WFDB files. The worker scores native 100 Hz
inputs that pass signal checks. Readable 500 Hz patient recordings go to
manual review at their original rate while the paired-release discrepancy is
under review. CSV and DICOM adapters are available for device qualification.

[Model, evaluation and Kaggle commands](docs/model.md) ·
[Device and attribution checks](docs/waveforms.md)
