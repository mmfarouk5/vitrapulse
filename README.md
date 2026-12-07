# VitraPulse

VitraPulse is a 12-lead ECG clinical review platform and machine learning pipeline. It lets patients upload ECG recordings for assigned doctors to inspect in their original waveform units and sampling rates, supported by optional multi-label model scores and doctor-only attribution overlays, before signing immutable versioned reports.

## Features

- **Patient and doctor web workspace**: Browser UI for account registration (with invitation codes for doctors), token or password sign-in, WFDB `.hea`/`.dat` upload, recording history tracking, interactive 12-lead waveform inspection (time window, mV/div gain, pan, and single-lead expand), draft clinical findings, repeat ECG requests, and signed report release/amendment.
- **Role-scoped FastAPI API and background worker**: Enforces patient ownership and doctor assignment on all recording, score, explanation, and report endpoints; stores original files in private S3-compatible object storage with SHA-256 checksums; and persists clinical state, immutable signed reports, and audit events in PostgreSQL.
- **Safe signal gating and waveform decoders**: Canonicalizes 12 leads (`I`, `II`, `III`, `aVR`, `aVL`, `aVF`, `V1`–`V6`), records non-destructive quality flags (`missing_samples`, `constant_lead`, `possible_clipping`, `channel_skew`, etc.), routes unreadable or unvalidated 500 Hz recordings to `manual_review` while keeping originals readable, and provides shared WFDB, CSV, and DICOM waveform readers in `vitrapulse.devices`.
- **PTB-XL 1.0.3 data and label pipeline**: Audits `ptbxl_database.csv` and `scp_statements.csv`, enforces patient-disjoint `strat_fold` splits (1–8 train, 9 validation, 10 test), maps diagnostic statements into seven ordered targets (`NORM`, `MI`, `ISCHEMIA`, `STTC`, `BBB`, `OTHER_CD`, `HYP`), builds memory-mapped `100hz-v2` datasets, and extracts age/sex demographic features.
- **Model training, evaluation, and explainability**: Trains five configurable PyTorch architectures (`baseline-cnn-v1`, `baseline-cnn-age-sex-v1`, `per-lead-cnn-v1`, `lstm-v1`, `per-lead-cnn-lstm-v1`), selects the lowest validation BCE epoch, fits validation F1 thresholds, exports frozen `bundle.pt` artifacts, runs held-out test evaluation with patient-cluster bootstrap 95% confidence intervals, and computes Integrated Gradients overlays aligned to native leads.
- **Experiment tracking and Kaggle staging**: Logs parameters, metrics, bundles, and reports to MLflow (local SQLite by default), emits UTC JSON logs with correlation/run IDs, and packages self-contained Kaggle GPU training or preprocessing jobs.

## Tech Stack

- **Language & Packaging**: Python 3.13+, `uv` (`uv_build`)
- **ML & Signal Processing**: PyTorch (`torch >=2.8,<2.10`), NumPy, SciPy, scikit-learn, `wfdb`, `pydicom`
- **Experiment Tracking**: MLflow (`training` dependency group)
- **Backend & Storage**: FastAPI, Uvicorn, `python-multipart`, `psycopg[binary]`, `boto3`, PostgreSQL 16, RustFS (S3-compatible object storage), Docker Compose
- **Frontend**: Vanilla HTML, CSS, and ES modules served by FastAPI (`src/vitrapulse/web/`)
- **Testing & Code Quality**: `pytest`, `httpx`, `playwright` (Chromium), `ruff`, `pre-commit`

## Project Structure

```text
vitrapulse/
├── compose.yaml                  # Local PostgreSQL 16 and RustFS object storage services
├── pyproject.toml                # Package metadata, dependencies, and Ruff settings
├── uv.lock                       # Locked Python dependencies
├── .python-version               # Pinned Python version (3.13)
├── .pre-commit-config.yaml       # Ruff lint and format hooks
├── AGENTS.md                     # Repository clinical, ML, and engineering rules
├── configs/                      # TOML experiment configs for CNN, LSTM, and hybrid models
├── docs/
│   └── ui-design-preview.html    # Standalone UI design preview
├── scripts/
│   ├── local-env.sh              # Shell environment helper for local Compose services
│   ├── run-local                 # Interactive local demo launcher (Docker + worker + API)
│   └── test-workflow.sh          # Ephemeral integration and Playwright browser test runner
├── src/vitrapulse/
│   ├── ptbxl.py                  # PTB-XL 1.0.3 metadata reader and patient-split verifier
│   ├── labels.py                 # Seven-target diagnostic statement mapping policy
│   ├── label_audit.py            # CLI to audit PTB-XL label counts and CSV checksums
│   ├── signals.py                # 12-lead canonicalization, unit scaling, and quality checks
│   ├── waveforms.py              # WFDB reader and PTB-XL 100 Hz record preparation
│   ├── devices.py                # WFDB, CSV, and DICOM waveform decoders
│   ├── waveform_comparison.py    # CLI comparing downsampled 500 Hz vs native 100 Hz pairs
│   ├── preprocess.py             # CLI to build signals.f32, index.jsonl, and manifest.json
│   ├── demographics.py           # CLI to extract and validate PTB-XL age and sex features
│   ├── model.py                  # PyTorch ECGDataset backed by memmapped waveforms
│   ├── models/                   # BaselineCNN, DemographicCNN, PerLeadCNN, BaselineLSTM, PerLeadCNNLSTM
│   ├── experiment.py             # TOML experiment config loader and CLI override helpers
│   ├── train.py                  # Training CLI with validation BCE checkpoint selection
│   ├── evaluation.py             # Validation threshold fitting and held-out bootstrap evaluation CLI
│   ├── bundle.py                 # Frozen model bundle serialization and synthetic fixture helper
│   ├── explanations.py           # Integrated Gradients attribution aligned to native leads
│   ├── tracking.py               # MLflow tracking helper
│   ├── logging.py                # Structured UTC JSON logging formatter
│   ├── kaggle.py                 # CLI to stage self-contained Kaggle scripts and metadata
│   ├── kaggle_runner.py          # Runner executed inside Kaggle jobs and CPU fixture checks
│   ├── service/                  # FastAPI app, accounts/auth, SQL migrations, S3 store, worker CLI
│   └── web/                      # Patient, doctor, and settings single-page web UI
└── tests/                        # Unit, pipeline, workflow integration, and browser tests
```

## Requirements

- **Python**: `>= 3.13` (`.python-version` specifies `3.13`)
- **Package manager**: [`uv`](https://docs.astral.sh/uv/) (`uv_build >= 0.10.9, < 0.11`)
- **Docker & Docker Compose**: Required for running local PostgreSQL and RustFS services (`./scripts/run-local`, `./scripts/test-workflow.sh`, `compose.yaml`)
- **Chromium / Google Chrome** (optional): Required only to run Playwright browser tests in `tests/test_browser.py`
- **PTB-XL 1.0.3 dataset** (optional): Required only for full-release data auditing, preprocessing, and training outside synthetic fixtures

## Installation

1. Clone the repository and move into the project directory:

   ```bash
   git clone https://github.com/mmfarouk5/vitrapulse.git
   cd vitrapulse
   ```

2. Install all locked project, training, and development dependencies:

   ```bash
   uv sync --locked
   ```

   For training-only environments without development or test dependencies (`pytest`, `ruff`, `playwright`, `httpx`):

   ```bash
   uv sync --locked --no-dev --group training
   ```

3. Optionally install the pre-commit hooks:

   ```bash
   uv run pre-commit install
   ```

## Configuration

### Environment Variables

#### Service & Local Compose Stack

| Variable | Required | Default / Example | Description |
|---|---|---|---|
| `VP_DATABASE_URL` | Yes (service/worker) | `postgresql://vitrapulse:example_dev_password@127.0.0.1:55432/vitrapulse` | PostgreSQL connection URI |
| `VP_BUCKET` | Yes (service/worker) | `vitrapulse-originals` | Dedicated private S3 bucket name for raw waveforms |
| `VP_BUNDLE` | Yes (service/worker) | `models/bundle.pt` (`run-local`) / `artifacts/local/fixture.pt` (`local-env.sh`) | Path to frozen `.pt` model bundle |
| `VP_S3_ENDPOINT` | No | `http://127.0.0.1:59000` | Custom S3 endpoint URL (used for local RustFS) |
| `AWS_ACCESS_KEY_ID` | For S3 auth | `vitrapulse` | S3 access key used by `boto3` |
| `AWS_SECRET_ACCESS_KEY` | For S3 auth | `example_dev_password` | S3 secret key used by `boto3` |
| `AWS_REGION` | No | `us-east-1` | AWS/S3 region passed to `boto3` |
| `AWS_EC2_METADATA_DISABLED` | No | `true` | Disables EC2 instance metadata lookups in local dev |
| `VP_SCORING_PAUSED` | No | unset (`1` pauses scoring) | Pauses worker inference (`paused` state) while keeping clinical review active |
| `VP_LOCAL_PASSWORD` | Yes (`compose.yaml`, `local-env.sh`) | `example_dev_password` | URL-safe password (`[a-zA-Z0-9_-]`) for local Postgres and RustFS |
| `VP_POSTGRES_PORT` | No (`compose.yaml`) | `55432` | Host port mapped to Postgres container port `5432` |
| `VP_OBJECT_PORT` | No (`compose.yaml`) | `59000` | Host port mapped to RustFS container port `9000` |
| `VP_WEB_PORT` | No (`scripts/run-local`) | `8000` | Local HTTP port for the interactive demo web server |

#### Experiment Tracking & Tests

| Variable | Required | Default / Example | Description |
|---|---|---|---|
| `MLFLOW_TRACKING_URI` | No | `sqlite:///<output>/mlflow/tracking.db` | Overrides MLflow tracking URI unless `--tracking-uri` or `[tracking].tracking_uri` is set |
| `MLFLOW_EXPERIMENT_NAME` | No | `vitrapulse` | Overrides MLflow experiment name unless `--experiment-name` or `[tracking].experiment_name` is set |
| `VP_INTEGRATION` | No | unset (`1` enables DB/S3 tests) | Enables PostgreSQL/RustFS workflow and browser tests (set automatically by `scripts/test-workflow.sh`) |
| `VITRAPULSE_PTBXL_ROOT` | No | `/path/to/ptbxl-1.0.3` | Enables `tests/test_waveform_release.py` against a full PTB-XL 1.0.3 directory |
| `VITRAPULSE_CHROMIUM` | No | auto-detected Chrome/Playwright | Custom Chromium executable path for `tests/test_browser.py` |
| `VP_ACCEPTANCE_RUN` | No | `/path/to/run_dir` | Directory containing `bundle.pt` to test worker parity in `tests/test_review_workflow.py` |

### Experiment Configuration Files

Model training and tracking settings live in TOML files under `configs/`:

| File | Architecture | Description |
|---|---|---|
| `configs/baseline_cnn.toml` | `baseline-cnn-v1` | Four-block 1D CNN (`[32, 64, 128, 128]`, kernel size 3) |
| `configs/baseline_cnn_age_sex.toml` | `baseline-cnn-age-sex-v1` | Baseline 1D CNN fused with standardized age and sex features (`expected_dataset_version` pinned to PTB-XL 1.0.3 `100hz-v2`) |
| `configs/per_lead_cnn_late.toml` | `per-lead-cnn-v1` | Grouped per-lead CNN (`branch_channels = [8, 16, 32, 32]`, late fusion) |
| `configs/per_lead_cnn_mid.toml` | `per-lead-cnn-v1` | Grouped per-lead CNN (`branch_channels = [8, 16]`, `joint_channels = [96, 96]`, mid fusion) |
| `configs/lstm_bidirectional.toml` | `lstm-v1` | 2-layer bidirectional LSTM (`hidden_size = 64`) |
| `configs/lstm_unidirectional.toml` | `lstm-v1` | 2-layer unidirectional LSTM (`hidden_size = 64`) |
| `configs/per_lead_cnn_mid_lstm.toml` | `per-lead-cnn-lstm-v1` | Per-lead CNN + mid joint fusion + 2-layer bidirectional LSTM with `grad_clip = 1.0` |

## Usage

### 1. Run the Local Web Workspace (Interactive Demo)

The launcher starts PostgreSQL and RustFS via Docker Compose, initializes the database and bucket, creates demo patient and doctor accounts (stored under `artifacts/local/launcher/`), and starts both the background worker and FastAPI server:

```bash
./scripts/run-local
```

Then open `http://127.0.0.1:8000` in two browser sessions (one patient, one doctor) using the credentials printed by the launcher. If `models/bundle.pt` does not exist, scoring starts in paused mode (`--paused`) while recording upload, original waveform viewing, and report signing remain active.

To generate a 48-hour doctor registration invitation token while `./scripts/run-local` is running:

```bash
./scripts/run-local invite-doctor doctor@example.test
```

### 2. Run the Service Components Manually

Start PostgreSQL and RustFS with Docker Compose and export the local development environment:

```bash
export VP_LOCAL_PASSWORD="example_dev_password"
docker compose up -d --wait
. ./scripts/local-env.sh
```

Initialize the database migrations, private object bucket, and an optional synthetic fixture model bundle at `$VP_BUNDLE`:

```bash
uv run --locked python -m vitrapulse.service init --fixture-bundle
```

Provision token-based users, assign a doctor, generate a doctor invitation, or set email/password credentials:

```bash
uv run --locked python -m vitrapulse.service user patient
uv run --locked python -m vitrapulse.service user doctor
uv run --locked python -m vitrapulse.service assign <PATIENT_UUID> <DOCTOR_UUID>
uv run --locked python -m vitrapulse.service invite-doctor doctor@example.com
uv run --locked python -m vitrapulse.service set-password <USER_UUID> user@example.com
```

Start the worker and FastAPI web server in separate terminals (with `scripts/local-env.sh` sourced):

```bash
uv run --locked python -m vitrapulse.service worker
```

```bash
uv run --locked uvicorn vitrapulse.service.api:create_app --factory --host 127.0.0.1 --port 8000
```

Worker options: `--once` processes a single queued job or deletion cleanup and exits; `--paused` transitions scorable jobs to `paused` without loading the model bundle. Note that `POST /api/recordings` currently accepts paired `.hea` and `.dat` WFDB uploads (up to 8 MiB per file).

### 3. Audit and Prepare PTB-XL 1.0.3 Data

Verify PTB-XL 1.0.3 CSV metadata and patient-disjoint fold splits:

```bash
uv run --locked python -m vitrapulse.ptbxl --dataset-root /path/to/ptbxl-1.0.3
```

Audit diagnostic statement mapping counts and CSV SHA-256 digests:

```bash
uv run --locked python -m vitrapulse.label_audit --dataset-root /path/to/ptbxl-1.0.3
```

Compare downsampled 500 Hz recordings against native 100 Hz training pairs:

```bash
uv run --locked python -m vitrapulse.waveform_comparison --dataset-root /path/to/ptbxl-1.0.3
```

Build the versioned 100 Hz training/validation/test matrix (`data/processed/ptbxl-1.0.3/100hz-v2/` by default):

```bash
uv run --locked python -m vitrapulse.preprocess --dataset-root /path/to/ptbxl-1.0.3
```

To build a synthetic/fixture dataset without release-count verification:

```bash
uv run --locked python -m vitrapulse.preprocess \
  --dataset-root /path/to/fixture \
  --fixture \
  --output-dir artifacts/local/fixture-dataset
```

Extract age and sex features when training `configs/baseline_cnn_age_sex.toml`:

```bash
uv run --locked python -m vitrapulse.demographics \
  --metadata-csv /path/to/ptbxl-1.0.3/ptbxl_database.csv \
  --dataset data/processed/ptbxl-1.0.3/100hz-v2 \
  --output data/processed/ptbxl-1.0.3/100hz-v2/ptbxl-age-sex-v1.json
```

### 4. Train, Validate, and Evaluate Models

Train a model on the prepared dataset (selects the lowest validation BCE epoch, fits validation thresholds, logs to MLflow, and writes `bundle.pt`):

```bash
uv run --locked python -m vitrapulse.train \
  --config configs/baseline_cnn.toml \
  --dataset data/processed/ptbxl-1.0.3/100hz-v2 \
  --output artifacts/baseline-cnn/run
```

For `configs/baseline_cnn_age_sex.toml`, add `--demographics data/processed/ptbxl-1.0.3/100hz-v2/ptbxl-age-sex-v1.json`.

Evaluate a frozen `bundle.pt` on the held-out test split (`strat_fold == 10`) with patient-cluster bootstrap 95% confidence intervals (add `--baseline-report <path>` to compute deltas against a baseline `test.json`, and `--demographics` for age/sex bundles):

```bash
uv run --locked python -m vitrapulse.evaluation test \
  --dataset data/processed/ptbxl-1.0.3/100hz-v2 \
  --bundle artifacts/baseline-cnn/run/bundle.pt \
  --output artifacts/baseline-cnn/evaluation/test.json
```

To fit thresholds and export `bundle.pt` from a saved `{"settings": ..., "weights": ...}` checkpoint directly:

```bash
uv run --locked python -m vitrapulse.evaluation validate \
  --dataset data/processed/ptbxl-1.0.3/100hz-v2 \
  --checkpoint /path/to/checkpoint.pt \
  --output artifacts/baseline-cnn/run
```

### 5. Stage Kaggle Jobs and Run Offline CPU Fixtures

Generate a self-contained Kaggle script (`run.py`) and `kernel-metadata.json`:

```bash
uv run --locked python -m vitrapulse.kaggle \
  --job-id owner/vitrapulse-baseline \
  --config configs/baseline_cnn.toml \
  --output artifacts/kaggle-baseline/job
```

Use `--preprocess-only` to stage a job that saves `100hz-v2` as Kaggle kernel output instead of training.

Run any staged Kaggle script locally in offline synthetic CPU fixture mode:

```bash
uv run --locked python artifacts/kaggle-baseline/job/run.py \
  --fixture \
  --output artifacts/local/kaggle-fixture
```

## Development and Testing

Run the unit and pipeline test suite (automatically skips PostgreSQL/S3 integration tests unless `VP_INTEGRATION=1` and skips full-release waveform checks unless `VITRAPULSE_PTBXL_ROOT` is set):

```bash
uv run pytest
```

Run the full integration and Playwright browser test suite against ephemeral Docker Compose Postgres and RustFS instances:

```bash
./scripts/test-workflow.sh
```

Run the optional full PTB-XL 1.0.3 waveform verification test:

```bash
VITRAPULSE_PTBXL_ROOT=/path/to/ptbxl-1.0.3 uv run pytest tests/test_waveform_release.py
```

Run Ruff lint fixes and formatting via pre-commit (or directly):

```bash
uv run pre-commit run --all-files
```

```bash
uv run --locked ruff check --fix --force-exclude
uv run --locked ruff format --force-exclude
```
