# VitraPulse coding instructions

These instructions apply to the whole repository. VitraPulse helps a doctor review a 12-lead ECG. The doctor reads the original waveform and decides what to include in the signed report.

## Work on the assigned task

- Read the task in `vitrapulse-coding-tasks.md`. Check its dependencies and acceptance criteria against the code. Use `vitrapulse-system-plan.md` for design decisions and `ptbxl-eda.ipynb` for the data checks.
- Keep each pull request focused on the assigned task. Reuse existing code, paths and commands when they meet its criteria. T01 sets up the package and code checks. T05 is the first data milestone.
- Use small synthetic ECGs and test weights while building the app. T08 prepares a private Kaggle job and tests it locally. Submit the first full training job through the Kaggle CLI at T18, after the T17 end-to-end test passes. Keep submission out of CI.

## Python and local checks

Use `uv` to manage the installable `src/vitrapulse/` package. Commit dependency changes in `pyproject.toml` and `uv.lock` together. Keep notebooks for exploratory data analysis (EDA). Put signal preparation, label mapping, training and inference in the package so the CLI, Kaggle job and API worker can share them.

After T01, use these commands from the repository root.

```bash
uv sync --locked
uv run pre-commit install
uv run pytest
uv run pre-commit run --all-files
```

Keep `.pre-commit-config.yaml` at the repository root. Run Ruff lint fixes before Ruff formatting on Python files and notebooks. Review any edits made by the hooks. CI must run with fixtures, without Kaggle credentials or the full dataset.

## Data and labels

- Use PTB-XL 1.0.3 from `prinintya/ptbxl-103`. Read the dataset root from configuration. Use `strat_fold` 1–8 for training, 9 for validation and 10 for the held-out test. Verify that each patient belongs to one split. Both rates of the same ECG stay in that split.
- For the baseline, read the native 100 Hz WFDB pair from `filename_lr`. Use 10 seconds in physical mV. Match leads by name and return `[12, 1000]` in this order — I, II, III, aVR, aVL, aVF, V1–V6. The baseline must work with the two release tables and the 100 Hz waveforms alone.
- Use one signal preparation function for training and uploads. Preserve the original waveform, rate and scale for the doctor. Record quality flags and affected leads. Route readable ECGs with unusable signals or unsupported durations to manual review. Fit any later normalization on training data only.
- Map each statement using rows with `diagnostic == 1` in `scp_statements.csv`. Combine the matches for each ECG. Use the following order in labels, masks, logits, thresholds and API scores.

| Output | Diagnostic statement rule |
|---|---|
| 1. `NORM` | Class `NORM` |
| 2. `MI` | Class `MI`, including injury statements |
| 3. `ISCHEMIA` | Class `STTC` with subclass `ISC_`, `ISCA` or `ISCI` |
| 4. `STTC` | All remaining subclasses of `STTC` |
| 5. `BBB` | Class `CD` with subclass `IRBBB`, `CRBBB`, `ILBBB` or `CLBBB` |
| 6. `OTHER_CD` | All remaining subclasses of `CD` |
| 7. `HYP` | Class `HYP` |

For each target, positive likelihood from any supporting code makes the target positive. If its only evidence has likelihood zero, mask that target out of loss and metrics. If a record has no mapped diagnosis or only unknown likelihoods, mask all seven targets and keep the record in the audit index. On other records, an unlisted target counts as zero for the annotation task. Keep source codes and likelihoods. Preserve and flag overlaps between `NORM` and other targets.

Write versioned outputs under `data/processed/`. At T05, account for all 21,799 ECGs. Before waveform exclusions, the label policy gives 17,073 training, 2,145 validation and 2,157 test records. Report signal failures separately.

## Model and evaluation

- Build the first PyTorch 1D CNN from scratch. Use Conv1d blocks with 32, 64 and 128 channels, ReLU, downsampling and global average pooling. Input is `[batch, 12, 1000]`. Output is `[batch, 7]`.
- Compute binary cross-entropy with logits per target and average over unmasked entries. Skip an optimizer update when a batch has no usable entries. Apply sigmoid independently to each logit.
- Report macro AUROC, macro average precision and per-target metrics with support. State which metrics are undefined. Select thresholds on validation data. Freeze the model, preprocessing and thresholds before the held-out test. Resample patients when computing confidence intervals.
- Save weights, label order, preprocessing version and settings, thresholds, dataset version and code revision together. Test that reloading the bundle reproduces scores for a fixed input.

## Experiment tracking

- Use MLflow to track training and evaluation runs locally and on Kaggle. Manage MLflow through `uv`. Read the tracking URI and experiment name from configuration. Support a local tracking store for development, fixture tests and Kaggle jobs without a remote tracking server.
- Log training parameters, dataset and preprocessing versions, the split policy, random seed, code revision and aggregate metrics. Log the model bundle, frozen thresholds and aggregate evaluation report as artifacts when produced. Link held-out evaluation to the frozen training run.
- Include the MLflow run ID in structured training and evaluation logs. Keep patient identifiers, raw waveforms, individual predictions, clinical notes and credentials out of MLflow parameters, tags, metrics and artifacts.

## Uploads, access and reports

- Start with paired WFDB files (`.hea` and `.dat`). CSV and DICOM waveform readers must produce the same lead order, timing and units. Enable a device profile for patients only after testing a de-identified export from that device.
- Check patient ownership and doctor assignment on the FastAPI server, including direct file and report requests. Store original waveforms in private object storage. Store file keys, checksums and versioned results in PostgreSQL.
- A patient sees upload and review status, then the signed report after release. Keep draft findings, model scores and explanations out of patient responses. The assigned doctor can finish a review even if scoring or explanation fails.
- Make worker retries safe for the same recording and model version. Sign and release a report in one transaction. Keep each signed version and record later corrections as amendments. For doctor-only explanations, apply Integrated Gradients to the selected logit and align it with the original lead and time.

## Logs and pull requests

Write JSON logs to standard output with `timestamp` (UTC), `level`, `logger`, `message` and `correlation_id`. Carry the request ID from upload to worker, and attach a run ID to training events. On Kaggle, also save `train.jsonl`. Log counts, reason codes, metrics and elapsed time. Keep patient details, waveform values, scores for individual patients, clinical notes and credentials out of application logs. Store clinical access and report-release events in the audit store.

In the pull request, include the task ID, a short summary, its acceptance checklist, and the commands and results. Distinguish fixture checks from checks run on the full release. Name any check that still needs data, a device export or clinical review. Use scoped Conventional Commits, for example `chore(tooling): set up uv and code checks` or `feat(labels): map PTB-XL diagnostic statements`.
