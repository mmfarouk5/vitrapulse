# VitraPulse

VitraPulse is an AI-assisted remote cardiac monitoring platform intended to help clinicians review and interpret 12-lead electrocardiograms (ECGs). The system will process ECG recordings with a multi-label deep-learning model, present model outputs and carefully validated explanations to authorized clinical users, and support secure review, monitoring, auditability, and integration with clinical systems.

## Clone and set up the project

```bash
git clone https://github.com/mmfarouk5/vitrapulse.git
cd vitrapulse
uv sync --locked
```

Confirm that the package is importable and run the current smoke command:

```bash
uv run python -c "import vitrapulse; print('vitrapulse import successful')"
uv run vitrapulse
```

`uv sync --locked` installs the exact dependency versions recorded in
`uv.lock`. Commit `pyproject.toml` and the updated `uv.lock` together whenever
dependencies change.

## Dataset setup

The project uses the community-hosted
[PTB-XL 1.0.3 dataset on Kaggle](https://www.kaggle.com/datasets/prinintya/ptbxl-103).

Download and extract the dataset into `data/raw/`. You can do that through the
Kaggle website or with the Kaggle CLI after configuring your Kaggle credentials:

```bash
mkdir -p data/raw
uvx kaggle datasets download \
  prinintya/ptbxl-103 \
  --path data/raw \
  --unzip
```

Expected metadata files include `ptbxl_database.csv` and
`scp_statements.csv`. The waveform files distributed with the dataset are also
required for model development.

Validate the pinned dataset, construct the leakage-safe seven-label targets,
persist the model-ready 100 Hz arrays, and regenerate the aggregate distribution
evidence with:

```bash
uv run vitrapulse-data \
  --data-dir data/raw \
  --output docs/data/ptbxl_v1_0_3_distribution.json \
  --processed-dir data/processed/ptbxl-1.0.3/vp-7label-v1/100hz
```

The processed dataset is generated atomically and the command refuses to
replace an existing output. To deliberately regenerate it after a code, mapping,
or dataset change, repeat the command with `--overwrite`.

```text
data/processed/ptbxl-1.0.3/vp-7label-v1/100hz/
├── manifest.json
├── train/
│   ├── signals.npy
│   ├── targets.npy
│   ├── target_masks.npy
│   ├── ecg_ids.npy
│   ├── patient_ids.npy
│   └── quality_flags.npy
├── validation/               # same aligned files
└── test/                     # same aligned files
```

`signals.npy` contains median-centered `float32` ECGs with shape
`(records, 1000, 12)`. The remaining memory-mapped arrays align on their first
dimension. `manifest.json` records shapes, dtypes, file hashes, split counts,
lead/label order, preprocessing and quality settings, provenance, and the target
fingerprint.

The current artifact contains 21,373 quality-valid ECGs (17,071 train, 2,145
validation, and 2,157 test) and occupies about 979 MB. Two training ECGs are
excluded in the manifest after waveform checks: ECG 12722 has a flat lead and
ECG 20045 exceeds the configured amplitude bound. VP-02 must use the processed
split counts and masks from this artifact rather than the earlier metadata-only
counts.

VP-02 can load the artifact without reading it fully into memory:

```python
from pathlib import Path

from vitrapulse.data import load_processed_dataset

dataset = load_processed_dataset(Path("data/processed/ptbxl-1.0.3/vp-7label-v1/100hz"))
train = dataset.splits["train"]
first_signal = train.signals[0]
first_target = train.targets[0]
first_target_mask = train.target_masks[0]
```

Regenerate the class-distribution and imbalance report from those exact
processed targets with:

```bash
uv run vitrapulse-class-report \
  --processed-dir data/processed/ptbxl-1.0.3/vp-7label-v1/100hz \
  --output docs/data/class_distribution_report.md
```

The report separates observed negatives from masked targets and presents exact
positive support, prevalence, negative-to-positive ratios, and multi-label
cardinality for train, validation, test, and the combined processed dataset.

The target order is `NORM, MI, ISCHEMIA, STTC, BBB, OTHER_CD, HYP`. Official
PTB-XL folds 1–8 are training, fold 9 is validation, and fold 10 is the final
test set. The command verifies upstream checksums, full diagnostic-code mapping,
patient separation, unknown/empty annotation policies, per-label support, and a
deterministic target fingerprint. See
[`docs/data/label_mapping_v1.md`](docs/data/label_mapping_v1.md) for the mapping
rationale and open clinical-review dependency.

The entire `data/` directory is ignored by Git. Never commit raw or processed
records, Kaggle credentials, or other private data. DVC is the planned data
versioning method, but it has not been configured yet. Until then, record the
dataset source and version in experiments and do not assume two local dataset
copies are identical.

Review the license and usage conditions supplied with the dataset before using
or redistributing it. Dataset licensing is separate from the source-code
license of this repository.

## Repository layout

```text
vitrapulse/
├── AGENTS.md                 # Repository development rules
├── README.md
├── pyproject.toml            # Package metadata and dependencies
├── uv.lock                   # Locked dependency graph
├── docs/data/                # Mapping rationale and aggregate data evidence
├── src/
│   └── vitrapulse/
│       └── data/             # Validated targets, splits, signals, and reports
├── tests/                    # Unit and integration tests
└── data/                     # Local data; ignored by Git
```

The structure will grow only when a working milestone requires it. Planned
package boundaries include data loading and validation, preprocessing, model
training, evaluation, prediction, and a thin API layer.

Notebooks may be added for EDA, visualization, and error analysis only. Shared
data processing, training, evaluation, and inference logic must live under
`src/vitrapulse/` and be imported by notebooks and applications.

## Development workflow

Create a short-lived branch from the latest `main`:

```bash
git switch main
git pull --ff-only
git switch -c feat/short-description
```

Make one focused change at a time. Add or update tests whenever behavior
changes, and update this README when commands, interfaces, or setup steps
change.

Use `uv` for dependency management:

```bash
# Runtime dependency
uv add <package>

# Development dependency
uv add --dev <package>
```

Do not add `requirements.txt` or use manual virtual environments as an
alternative dependency workflow. An exported requirements file should exist
only if a specific integration requires one.

Before opening a pull request, run:

```bash
uv run pre-commit run --all-files
uv sync --locked
uv run ruff check .
uv run pytest
uv build
```

Install the Git hook once after cloning the repository:

```bash
uv run pre-commit install
```

Pre-commit checks file integrity and common security mistakes, then applies
Ruff lint fixes and formatting to Python files. If a hook changes a file,
review and stage the change before committing again.

For documentation-only changes, note when runtime tests are not applicable.
Never report a model metric, latency result, or deployment status without the
corresponding reproducible evidence.

## Planned commands

These interfaces are part of the project contract but are **not available yet**:

```bash
# Training
uv run python -m vitrapulse.training.train

# Evaluation
uv run python -m vitrapulse.evaluation.evaluate

# API
uv run uvicorn vitrapulse.api.main:app --host 0.0.0.0 --port 8000
```

When implemented, training and evaluation must run independently of Jupyter,
use the same package code as the API, and record the code, data, configuration,
seed, environment, and artifact versions needed to reproduce a result.

## Contribution guidelines

1. Read `AGENTS.md` and the current issue or milestone before changing code.
2. Keep production logic under `src/vitrapulse/` with type hints.
3. Keep data processing, model code, API routes, and infrastructure separate.
4. Add focused tests for successful behavior and at least one relevant failure
   case.
5. Avoid data leakage: split records using the agreed strategy before fitting
   learned preprocessing steps, and preserve patient/group boundaries where
   required.
6. Do not commit `.env`, credentials, raw data, model weights, checkpoints,
   build output, or local environments.
7. Use scoped [Conventional Commits](https://www.conventionalcommits.org/), for
   example `feat(data): validate ECG metadata` or
   `test(evaluation): cover missing labels`.
8. Open a pull request describing the change, verification commands and
   results, data/model compatibility impact, and remaining risks.

Do not deploy, publish packages or images, push model artifacts, promote a
model, or run paid cloud workloads without explicit approval.
