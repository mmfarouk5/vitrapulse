# VitraPulse agent instructions

These rules apply across the repository. VitraPulse helps a clinician review a 10-second, 12-lead ECG and sign a report. Patients can see their recording and review status immediately. Only a signed report can supply patient-facing findings.

## Start a task

- Read the assigned `VP-xx` task, its acceptance checkboxes, and the code and tests it affects. Make one change that a reviewer can verify. Use the [approved VitraPulse system design](https://chatgpt.com/library?file_id=libfile_c279a54d91ac81919ff2ae654a07b7d9&account_id=personal) for project contracts.
- Use an installable Python package under `src/vitrapulse/`. Keep notebooks for exploration. Put reusable logic in typed package functions. Share preprocessing between training and inference.
- Use `uv` for dependencies and commands. Commit `pyproject.toml` and `uv.lock` together when dependencies change. Keep settings in one place. Keep secrets, local environments, waveform data, and generated models outside Git.
- Run the project checks from the repository root. Use the type-check command configured in CI. When you add a training, evaluation, or API command, document the exact command and expected result in the README.

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Data and labels

- Pin PTB-XL v1.0.3. Read WFDB waveforms, check lead order and units, and preserve the original signal. Link both sample rates by ECG ID. The first serving contract is 100 Hz in millivolts, with shape `(12, 1000)` per ECG. Keep 500 Hz `(12, 5000)` for paired experiments.
- Use patient folds 1–8 for training, 9 for validation, and 10 for final testing. Fail the data check if any patient appears in two splits. Fit learned preprocessing on training patients only.
- Compare raw, filtered, and quality-screened inputs. Flag signal problems. Exclude only approved severe failures and record the reason. Version processed waveforms and manifests under `data/processed/`.
- Keep this output order in labels, tensors, thresholds, API results, and tests: `NORM, MI, ISCHEMIA, STTC, BBB, OTHER_CD, HYP`. Use a versioned SCP-ECG mapping and a seven-value known-label mask. Keep unknown targets out of loss and metrics. ISCHEMIA and STTC can both be positive when separate codes support them. Report positive, negative, and unknown counts per class and split.

## Train, evaluate, and export

- Start with the raw 100 Hz baseline. Train a PyTorch 1D CNN from scratch with three convolution blocks, global average pooling, seven outputs, and masked binary cross-entropy.
- Select models by macro-AUROC. Split fold 9 by patient for model selection and threshold tuning. Use patient-grouped cross-validation if counts are too small. Choose one research threshold per class by F1. Freeze the package before using fold 10. Report per-class counts and undefined metrics explicitly.
- Apply sigmoid exactly once. Set a flag when its score is **greater than or equal to** its threshold. Keep probability calibration out of the pipeline.
- Track each run in MLflow with its Git commit, manifest checksums, label mapping, settings, seed, dependencies, metrics, and artifacts. Package the PyTorch checkpoint, ONNX graph, preprocessing, input contract, class order, and thresholds together. Test ONNX scores against PyTorch within the approved tolerance and require identical flags at supported batch sizes.

## Intake, review, and delivery

- Keep FastAPI handlers small. For `POST /recordings`, return `202` with the recording ID, job ID, and status URL after durable intake. Scope the request key to the caller. The same key and payload return the same job. Return `409` for a changed payload under that key and `422` for invalid dimensions or an unsupported rate.
- Verify the waveform checksum in private, versioned object storage. In one PostgreSQL transaction, mark the recording ready and save the pending job for publication. Load the ONNX session once per worker. Use the package assigned to the job. Commit one result per job before acknowledging the queue message.
- Enforce access on each recording, job, and report. Keep identity mapping in a restricted store. Keep model output separate from signed reviews. Limit scores and explanation overlays to authorized clinicians. Use the matching PyTorch checkpoint for explanations and retain the metadata needed to reproduce them.
- Save the signed review and pending EHR delivery in one transaction. Send a FHIR DiagnosticReport linked to reviewed Observations. Use a stable report ID for retries. Link each signed correction to its previous version.

## Logs, tests, and release

- Write one JSON object per log line with `timestamp`, `level`, `logger`, `message`, and `correlation_id`. Carry the ID from intake through the queue, worker, and delivery. Log package version, duration, and safe error codes. Exclude waveform samples, patient identifiers, tokens, and report text. Keep unique IDs out of metric labels.
- Test a normal case, a boundary, and a failure for the changed behavior. Use a small fixed model fixture for API tests. For the full workflow, submit the same ECG twice, check for one job and one result, verify that the patient cannot read unsigned findings, then sign and confirm one logical hospital report. Test worker restarts and delivery retries when changing those paths.
- A person starts training. Drift alerts start an investigation. A named approver promotes the tested package from staging to production. Check API readiness with durable intake and worker readiness with a verified, loaded package. Test rollback of the image, preprocessing, model, and thresholds together.
- Use one branch and one PR per task. Include the task ID, checked acceptance criteria, run command, expected result, evidence, failure case, and one review question. Use scoped Conventional Commits, for example `feat(ingest): validate ECG lead order`. Merge to protected `main` after CI passes and the project owner approves. Tag the reviewed merge commit.

## Decisions that need an owner

| Before | Decision |
| --- | --- |
| Baseline training | Clinical and data leads approve examples for positive, negative, unknown, and conflicting labels. |
| Preprocessing selection | Clinical and signal leads approve filter settings and severe exclusion rules. |
| Staging | ML and platform leads set quality floors, export tolerance, supported batch sizes, and benchmark workload. |
| Clinical pilot | Clinical and hospital leads agree on sensitivity targets, urgent findings, escalation, and the hospital FHIR profile. |
| Production | Operations, the project owner, and the hospital privacy owner confirm recovery targets, rollback triggers, and Egypt hosting, retention, deletion, and access rules. |

When a task depends on an open decision, record the question in the task and identify its owner. Continue any work that is independent of that decision.
