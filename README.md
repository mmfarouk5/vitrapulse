# VitraPulse

## Train the ECG + age + sex experiment on Kaggle

This experiment uses the saved baseline's prepared PTB-XL 1.0.3 cohort and
training settings. The private Kaggle job mounts the baseline preprocessing job
and the public PTB-XL dataset. It builds a versioned age-and-sex file from the CSV,
then fits the age transform on folds 1–8 during training. Fold 9 selects the
checkpoint and thresholds.

From the repository root, stage the job locally and submit it when ready.

```bash
uv run --locked python -m vitrapulse.kaggle \
  --job-id mmfarouk/vitrapulse-baseline-age-sex \
  --config configs/baseline_cnn_age_sex.toml \
  --output artifacts/kaggle-age-sex/job

kaggle kernels push -p artifacts/kaggle-age-sex/job --accelerator NvidiaTeslaT4
```

After Kaggle finishes, download the bundle and evaluate it against the saved
baseline report on fold 10. Build the same metadata file locally using the raw CSV
and the prepared dataset if it is not already available.

```bash
kaggle kernels output mmfarouk/vitrapulse-baseline-age-sex -p artifacts/kaggle-age-sex/run

uv run --locked python -m vitrapulse.demographics \
  --metadata-csv data/raw/ptbxl_database.csv \
  --dataset data/processed/ptbxl-1.0.3/100hz-v2 \
  --output data/processed/ptbxl-1.0.3/100hz-v2/ptbxl-age-sex-v1.json

uv run --locked python -m vitrapulse.evaluation test \
  --config configs/baseline_cnn_age_sex.toml \
  --dataset data/processed/ptbxl-1.0.3/100hz-v2 \
  --demographics data/processed/ptbxl-1.0.3/100hz-v2/ptbxl-age-sex-v1.json \
  --bundle artifacts/kaggle-age-sex/run/bundle.pt \
  --baseline-report artifacts/kaggle-baseline/evaluation/test.json \
  --output artifacts/kaggle-age-sex/evaluation/test.json
```

The evaluation report includes candidate metrics, patient-bootstrap intervals,
and candidate-minus-baseline deltas. Use the resulting bundle for offline
evaluation.
