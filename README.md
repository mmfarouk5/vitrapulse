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
│   ├── dataset-and-preprocessing.md  # Full PTB-XL 1.0.3 dataset, label, and preprocessing spec
│   └── ui-design-preview.html        # Standalone UI design preview
├── results/
│   └── experiments.md                # Full validation/test tables, CIs, and per-target scores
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

## Dataset and Preprocessing

VitraPulse uses **PTB-XL 1.0.3** (`21,799` 12-lead ECGs from `18,869` patients). Each ECG is 10 seconds long at `100 Hz` in physical `mV` (`[12, 1000]` in lead order `I, II, III, aVR, aVL, aVF, V1–V6`).

| Split | Folds | Raw ECGs | Label-Eligible | Supervised (`100hz-v2`) |
|---|---|---:|---:|---:|
| Train | 1–8 | 17,418 | 16,947 | 16,946 |
| Validation | 9 | 2,183 | 2,132 | 2,132 |
| Test | 10 | 2,198 | 2,135 | 2,135 |
| **Total** | **1–10** | **21,799** | **21,214** | **21,213** |

- **Patient-disjoint splits**: No patient appears in more than one split.
- **Label mapping**: Diagnostic SCP statements (`diagnostic == 1`) map to 7 ordered targets: `NORM`, `MI`, `ISCHEMIA`, `STTC`, `BBB`, `OTHER_CD`, and `HYP`.
- **Exclusions**: `585` ECGs are excluded before splitting (`411` with no mapped diagnosis, `13` with unknown likelihood only, `161` with partial masks). One training ECG (`ecg_id=12722`, `constant_lead` on `V5`) fails quality checks, leaving `21,213` supervised ECGs.
- **Signal preparation**: Training and uploads share `vitrapulse.signals.prepare_signal`. Default inputs use raw `mV` (`normalization = "none"`). Optional transforms (`lead-scaling`, `lowpass`, `noise-augmentation`) and age/sex features (`ptbxl-age-sex-v1.json`) were also tested.

See [docs/dataset-and-preprocessing.md](docs/dataset-and-preprocessing.md) for label rules, per-target counts, and quality flags.

## Experiment Results Table

All models trained on `100hz-v2` using Kaggle `NvidiaTeslaT4` GPUs (`seed = 42`, `epochs = 15`, `batch_size = 32`). Metrics are on held-out test (`fold 10`, `n = 2,135`), except `EXP-04` and `EXP-05` which are on validation (`fold 9`, `n = 2,132`).

| ID | Model / Architecture | Key Settings | Macro AUROC | Macro Average Precision | Training Time | Notes |
|---|---|---|---:|---:|---|---|
| `EXP-01` | Baseline 1D CNN (`baseline-cnn-v1`) | `channels=[32,64,128,128]`, `k=3`, raw mV | 0.9202 | 0.7459 | [TODO] | Baseline benchmark |
| `EXP-02` | Baseline CNN + Age/Sex (`baseline-cnn-age-sex-v1`) | `EXP-01` + standardized `age` & `sex` | 0.9198 | 0.7451 | 8m 01s | No gain over `EXP-01` |
| `EXP-03` | Baseline CNN + Lead Scaling (`baseline-cnn-v1`) | `EXP-01` + train per-lead RMS scaling | 0.9213 | 0.7463 | 56s | Best fold-9 transform |
| `EXP-04` | Baseline CNN + Low-Pass (`baseline-cnn-v1`) | `EXP-01` + 4th-order 40 Hz Butterworth | 0.9237 (val) | 0.7392 (val) | 10m 03s | Fold 9 only (not tested) |
| `EXP-05` | Baseline CNN + Noise Aug (`baseline-cnn-v1`) | `EXP-01` + 50% sine drift & Gaussian noise | 0.9247 (val) | 0.7391 (val) | 7m 05s | Fold 9 only (not tested) |
| `EXP-06` | Per-Lead CNN, Late (`per-lead-cnn-v1`) | `branch=[8,16,32,32]`, `groups=12`, late fusion | 0.9160 | 0.7334 | 5m 57s | Weaker than joint CNN |
| `EXP-07` | Per-Lead CNN, Mid (`per-lead-cnn-v1`) | `branch=[8,16]`, `joint=[96,96]`, mid fusion | 0.9237 | 0.7549 | 6m 56s | Strong CNN gain |
| `EXP-08` | Unidirectional LSTM (`lstm-v1`) | 2 layers, `hidden=64`, `bidirectional=false` | 0.7310 | 0.3574 | 5m 57s | Weak on 1000-step input |
| `EXP-09` | Bidirectional LSTM (`lstm-v1`) | 2 layers, `hidden=64`, `bidirectional=true` | 0.7984 | 0.4836 | 8m 47s | Beats `EXP-08`, behind CNNs |
| **`EXP-10`** | **Per-Lead CNN + BiLSTM (`per-lead-cnn-lstm-v1`)** | `branch=[8,16]`, `joint=[96,96]`, 2L BiLSTM-64, `grad_clip=1.0` | **0.9245** | **0.7669** | 5m 31s | **Best overall** (best epoch 13) |

See [results/experiments.md](results/experiments.md) for 95% confidence intervals, validation comparisons, and per-target scores.

## Experiment Details

All experiments used `AdamW` (`lr = 0.001`, `weight_decay = 0.0001`), `batch_size = 32`, `epochs = 15`, `seed = 42`, and unweighted binary cross-entropy with logits. Checkpoints were chosen by lowest validation BCE.

### EXP-01: Baseline 1D CNN
- **Goal**: Build a clean 4-block 1D CNN baseline from scratch.
- **Architecture**: `BaselineCNN` (`baseline-cnn-v1`, 4 Conv1d blocks `[32, 64, 128, 128]`, 90,439 params).
- **Hyperparameters**: `kernel_size = 3`, `batch_norm = true`, `feature_dropout = 0.1`, `classifier_dropout = 0.3`, 15 epochs, `lr = 0.001`.
- **Data**: `100hz-v2` raw mV waveforms (`16,946` train, `2,132` val, `2,135` test).
- **Result**: Best epoch 13 (val BCE `0.2340`). Test Macro AUROC `0.9202`, Macro average precision `0.7459`.
- **Conclusion**: Strong baseline; sets the benchmark for all follow-up changes.

### EXP-02: Baseline CNN + Age and Sex
- **Goal**: Test if patient age and sex improve ECG classification.
- **Architecture**: `DemographicCNN` (`baseline-cnn-age-sex-v1`, concatenates `[age_z, sex]` before the MLP head, 90,567 params).
- **Hyperparameters**: Same as `EXP-01`, plus standardized age (capped at 90) and binary sex.
- **Data**: `100hz-v2` paired with `ptbxl-age-sex-v1.json`.
- **Result**: Best epoch 13 (val BCE `0.2377`). Test Macro AUROC `0.9198`, Macro average precision `0.7451`.
- **Conclusion**: Late concatenation of age and sex did not improve over waveform-only `EXP-01`.

### EXP-03: Baseline CNN + Per-Lead RMS Scaling
- **Goal**: Check if equalizing per-lead amplitude scales helps learning.
- **Architecture**: `BaselineCNN` (`baseline-cnn-v1`, 90,439 params).
- **Hyperparameters**: Same as `EXP-01`, plus deterministic division by training-set per-lead RMS (`rms_mv`).
- **Data**: `100hz-v2` with training-fitted lead scaling.
- **Result**: Best epoch 13 (val BCE `0.2333`). Test Macro AUROC `0.9213`, Macro average precision `0.7463`.
- **Conclusion**: Slight gain over `EXP-01` (`+0.0022` val average precision); selected as the best preprocessing transform on fold 9.

### EXP-04: Baseline CNN + 40 Hz Low-Pass Filter
- **Goal**: Test if removing high-frequency noise above 40 Hz improves performance.
- **Architecture**: `BaselineCNN` (`baseline-cnn-v1`, 90,439 params).
- **Hyperparameters**: Same as `EXP-01`, plus 4th-order zero-phase Butterworth filter (`cutoff_hz = 40.0`).
- **Data**: `100hz-v2` filtered on train and validation (`fold 9` only).
- **Result**: Best epoch 13 (val BCE `0.2347`). Val Macro AUROC `0.9237`, Macro average precision `0.7392`.
- **Conclusion**: No meaningful gain over `EXP-01` on fold 9 (`+0.0005` val average precision); not promoted to test.

### EXP-05: Baseline CNN + Noise Augmentation
- **Goal**: Test if synthetic baseline drift and noise improve robustness.
- **Architecture**: `BaselineCNN` (`baseline-cnn-v1`, 90,439 params).
- **Hyperparameters**: Same as `EXP-01`, plus training augmentation (`p = 0.5`, sine drift `0.15–0.35 Hz` up to `0.08 mV`, Gaussian `std = 0.01 mV`).
- **Data**: `100hz-v2` (`fold 9` validation evaluation only).
- **Result**: Best epoch 13 (val BCE `0.2338`). Val Macro AUROC `0.9247`, Macro average precision `0.7391`.
- **Conclusion**: Gain on fold 9 was too small (`+0.0004` val average precision); not promoted to test.

### EXP-06: Per-Lead CNN with Late Fusion
- **Goal**: Test keeping all 12 leads separate until global pooling.
- **Architecture**: `PerLeadCNN` (`per-lead-cnn-v1`, grouped `groups=12` conv blocks `[8, 16, 32, 32]`, no joint convs, 87,399 params).
- **Hyperparameters**: `kernel_size = 3`, `hidden_features = 64`, `feature_dropout = 0.1`, `classifier_dropout = 0.3`.
- **Data**: `100hz-v2` raw mV waveforms.
- **Result**: Best epoch 13 (val BCE `0.2400`). Test Macro AUROC `0.9160`, Macro average precision `0.7334`.
- **Conclusion**: Pure per-lead branches miss spatial cross-lead patterns needed for ECG diagnosis.

### EXP-07: Per-Lead CNN with Mid Fusion
- **Goal**: Learn per-lead morphology first, then fuse across leads before pooling.
- **Architecture**: `PerLeadCNN` (`per-lead-cnn-v1`, 2 grouped blocks `[8, 16]` + 2 joint blocks `[96, 96]`, 95,463 params).
- **Hyperparameters**: `kernel_size = 3`, `hidden_features = 64`, `feature_dropout = 0.1`, `classifier_dropout = 0.3`.
- **Data**: `100hz-v2` raw mV waveforms.
- **Result**: Best epoch 13 (val BCE `0.2301`). Test Macro AUROC `0.9237`, Macro average precision `0.7549`.
- **Conclusion**: Clear improvement over both `EXP-01` and `EXP-06`; mid-stage cross-lead fusion works well.

### EXP-08: Unidirectional LSTM
- **Goal**: Test a recurrent model directly on 100 Hz ECG time steps.
- **Architecture**: `BaselineLSTM` (`lstm-v1`, 2-layer unidirectional LSTM with temporal mean pooling, 57,863 params).
- **Hyperparameters**: `hidden_size = 64`, `num_layers = 2`, `bidirectional = false`, `lstm_dropout = 0.2`, `classifier_dropout = 0.3`.
- **Data**: `100hz-v2` raw mV waveforms reshaped to `[1000, 12]`.
- **Result**: Best epoch 2 (val BCE `0.3864`). Test Macro AUROC `0.7310`, Macro average precision `0.3574`.
- **Conclusion**: Raw 1,000-step sequences are too long for a small unidirectional LSTM to learn well.

### EXP-09: Bidirectional LSTM
- **Goal**: Check if reading forward and backward sequence context improves the LSTM.
- **Architecture**: `BaselineLSTM` (`lstm-v1`, 2-layer bidirectional LSTM with temporal mean pooling, 147,975 params).
- **Hyperparameters**: `hidden_size = 64`, `num_layers = 2`, `bidirectional = true`, `lstm_dropout = 0.2`, `classifier_dropout = 0.3`.
- **Data**: `100hz-v2` raw mV waveforms reshaped to `[1000, 12]`.
- **Result**: Best epoch 15 (val BCE `0.3449`). Test Macro AUROC `0.7984`, Macro average precision `0.4836`.
- **Conclusion**: Bidirectional context helps over `EXP-08`, but raw LSTMs still trail CNNs by a wide margin.

### EXP-10: Per-Lead CNN + Mid Fusion + Bidirectional LSTM
- **Goal**: Combine the mid-fusion per-lead CNN (`EXP-07`) with a BiLSTM sequence encoder.
- **Architecture**: `PerLeadCNNLSTM` (`per-lead-cnn-lstm-v1`, `branch=[8, 16]`, `joint=[96, 96]` downsampling to 62 steps, then 2-layer BiLSTM, 279,783 params).
- **Hyperparameters**: `kernel_size = 3`, `lstm_hidden = 64`, `lstm_layers = 2`, `bidirectional = true`, `lstm_dropout = 0.2`, `grad_clip = 1.0`.
- **Data**: `100hz-v2` raw mV waveforms.
- **Result**: Best epoch 13 (val BCE `0.2313`). Test Macro AUROC **0.9245**, Macro average precision **0.7669**.
- **Conclusion**: Best overall model; CNN downsampling lets the BiLSTM model temporal rhythm cleanly.

## Best Model

- **Name**: `PerLeadCNNLSTM` (`per-lead-cnn-lstm-v1`, `EXP-10`, config [`configs/per_lead_cnn_mid_lstm.toml`](configs/per_lead_cnn_mid_lstm.toml)).
- **Reason**: Achieved the highest held-out test Macro AUROC (`0.9245`, 95% CI `[0.9172, 0.9312]`) and Macro average precision (`0.7669`, 95% CI `[0.7473, 0.7859]`).
- **File location**: `models/bundle.pt` (archived on the `artifacts` branch at `artifacts/kaggle-per-lead-mid-lstm/run/bundle.pt`).

```python
from pathlib import Path
import torch
from vitrapulse.bundle import load_bundle
from vitrapulse.labels import LABEL_ORDER
from vitrapulse.signals import prepare_signal
from vitrapulse.waveforms import read_wfdb

model, meta = load_bundle(Path("models/bundle.pt"))
prepared = prepare_signal(read_wfdb("data/raw/records100/00000/00001_lr"))
assert prepared.model_input_mv is not None

with torch.inference_mode():
    x = torch.from_numpy(prepared.model_input_mv).unsqueeze(0)
    probs = model(x).sigmoid().squeeze(0).tolist()

results = {
    label: (round(prob, 3), prob >= thresh)
    for label, prob, thresh in zip(LABEL_ORDER, probs, meta["thresholds"], strict=True)
}
print(results)
```

## Lessons Learned and Next Steps

### Lessons Learned

- **Mid cross-lead fusion matters**: Mixing leads after two per-lead blocks (`EXP-07`) beat both the joint baseline (`EXP-01`) and late fusion (`EXP-06`).
- **CNN + BiLSTM beats raw LSTMs**: Compressing 1,000 samples to 62 steps with CNN blocks made the BiLSTM (`EXP-10`) accurate and fast.
- **Simple demographic fusion did not help**: Appending `age` and `sex` before the classifier (`EXP-02`) slightly hurt performance.
- **Preprocessing gains were small**: Per-lead RMS scaling (`EXP-03`) gave a slight boost over raw mV, while low-pass filtering and noise augmentation gave negligible gains on fold 9.
- **Hardest targets**: On `EXP-10`, test average precision is high on `BBB` (`0.9411`) and `NORM` (`0.9188`), but lower on `STTC` (`0.6039`) and `HYP` (`0.6384`).

### Next Steps

- Test combining per-lead RMS scaling (`EXP-03`) with `PerLeadCNNLSTM` (`EXP-10`).
- Address class imbalance on `HYP`, `STTC`, and `OTHER_CD` using class-weighted BCE or focal loss, plus learning-rate scheduling.
- Validate real `500 Hz` device exports before enabling scoring on `500 Hz` clinical uploads.
- [TODO] Add target clinical sensitivity/specificity goals and clinician pilot review outcomes.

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
