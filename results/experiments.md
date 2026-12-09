# Experiment Results

All 10 experiments were trained on PTB-XL 1.0.3 (`100hz-v2`: `16,946` train, `2,132` validation, `2,135` test) on Kaggle `NvidiaTeslaT4` GPUs (`seed = 42`, `batch_size = 32`, `epochs = 15`, `AdamW`, `lr = 0.001`, `weight_decay = 0.0001`).

For each run:
- The checkpoint with the lowest validation BCE (`fold 9`) was selected.
- Per-label probability thresholds were fitted on validation (`fold 9`) to maximize F1 (highest threshold on ties) for sensitivity, specificity, and precision reporting.
- Held-out test (`fold 10`) evaluation ran once on frozen bundles with 1,000-repetition patient-cluster bootstrap 95% confidence intervals.

## 1. Metric Definitions

- **Macro AUROC**: Unweighted mean of ROC AUC across all 7 targets.
- **Macro Average Precision**: Unweighted mean of Average Precision (area under the precision-recall curve) across all 7 targets.
- **Sensitivity, Specificity, Precision**: Computed per target on held-out test using the frozen validation thresholds.

## 2. Held-Out Test Summary (`fold 10`, n = 2,135)

| ID | Config / Run | Params | Best Epoch | Val BCE | Macro AUROC [95% CI] | Macro Average Precision [95% CI] | Train Time |
|---|---|---:|---:|---:|---|---|---|
| `EXP-01` | `baseline-cnn-v1` | 90,439 | 13 | 0.2340 | 0.9202 [0.9129, 0.9270] | 0.7459 [0.7263, 0.7659] | [TODO] |
| `EXP-02` | `baseline-cnn-age-sex-v1` | 90,567 | 13 | 0.2377 | 0.9198 [0.9123, 0.9265] | 0.7451 [0.7249, 0.7651] | 8m 01s (480.6s) |
| `EXP-03` | `baseline-cnn-v1` + lead scaling | 90,439 | 13 | 0.2333 | 0.9213 [0.9138, 0.9280] | 0.7463 [0.7268, 0.7669] | 56s (55.8s) |
| `EXP-06` | `per-lead-cnn-v1` (late fusion) | 87,399 | 13 | 0.2400 | 0.9160 [0.9081, 0.9229] | 0.7334 [0.7131, 0.7539] | 5m 57s (357.3s) |
| `EXP-07` | `per-lead-cnn-v1` (mid fusion) | 95,463 | 13 | 0.2301 | 0.9237 [0.9164, 0.9301] | 0.7549 [0.7353, 0.7754] | 6m 56s (416.5s) |
| `EXP-08` | `lstm-v1` (unidirectional) | 57,863 | 2 | 0.3864 | 0.7310 [0.7163, 0.7442] | 0.3574 [0.3434, 0.3779] | 5m 57s (357.5s) |
| `EXP-09` | `lstm-v1` (bidirectional) | 147,975 | 15 | 0.3449 | 0.7984 [0.7861, 0.8094] | 0.4836 [0.4618, 0.5092] | 8m 47s (526.8s) |
| **`EXP-10`** | **`per-lead-cnn-lstm-v1` (mid + BiLSTM)** | **279,783** | **13** | 0.2313 | **0.9245 [0.9172, 0.9312]** | **0.7669 [0.7473, 0.7859]** | 5m 31s (331.3s) |

*Note on training time*: On Kaggle, Epoch 1 took 258–436s on cold runs because `np.memmap` faulted the 1.0 GB `signals.f32` file into page cache. Epochs 2–15 ran in 3.2–19.0s/epoch. `EXP-03` ran with a warm page cache (7.4s in Epoch 1).

## 3. Validation Comparison (`fold 9`, n = 2,132)

All 10 experiments (including `EXP-04` and `EXP-05`, which were screened on fold 9 only and not promoted to held-out test) are compared below on validation (`fold 9`):

| ID | Model / Variant | Best Epoch | Val BCE | Val Macro AUROC | Val Macro Average Precision |
|---|---|---:|---:|---:|---:|
| `EXP-01` | `baseline-cnn-v1` | 13 | 0.2340 | 0.9241 | 0.7387 |
| `EXP-02` | `baseline-cnn-age-sex-v1` | 13 | 0.2377 | 0.9221 | 0.7341 |
| `EXP-03` | `baseline-cnn-v1` + lead scaling | 13 | 0.2333 | 0.9249 | 0.7408 |
| `EXP-04` | `baseline-cnn-v1` + low-pass (40 Hz) | 13 | 0.2347 | 0.9237 | 0.7392 |
| `EXP-05` | `baseline-cnn-v1` + noise aug | 13 | 0.2338 | 0.9247 | 0.7391 |
| `EXP-06` | `per-lead-cnn-v1` (late fusion) | 13 | 0.2400 | 0.9197 | 0.7343 |
| `EXP-07` | `per-lead-cnn-v1` (mid fusion) | 13 | **0.2301** | 0.9267 | 0.7479 |
| `EXP-08` | `lstm-v1` (unidirectional) | 2 | 0.3864 | 0.7350 | 0.3596 |
| `EXP-09` | `lstm-v1` (bidirectional) | 15 | 0.3449 | 0.8094 | 0.4896 |
| **`EXP-10`** | **`per-lead-cnn-lstm-v1`** | **13** | 0.2313 | **0.9278** | **0.7553** |

### Fold-9 Preprocessing Paired Bootstrap (`EXP-03`–`EXP-05` vs `EXP-01`)

Paired patient-cluster bootstrap deltas in Macro Average Precision on fold 9:
- `EXP-03` (`lead-scaling`): `+0.0022` (95% CI `[-0.0020, +0.0068]`) — selected for held-out test (`EXP-03`)
- `EXP-04` (`lowpass`): `+0.0005` (95% CI `[-0.0025, +0.0033]`)
- `EXP-05` (`noise-augmentation`): `+0.0004` (95% CI `[-0.0032, +0.0039]`)

On the 524 fold-9 ECGs with recorded artifacts (`baseline_drift`, `static_noise`, `burst_noise`, `electrodes_problems`), `lead-scaling` reached `0.9198` Macro AUROC / `0.7241` Macro Average Precision vs baseline `0.9206` Macro AUROC / `0.7238` Macro Average Precision.

## 4. Per-Target Held-Out Test Comparison: Baseline (`EXP-01`) vs Best (`EXP-10`)

| Target | Positives (n = 2,135) | `EXP-01` AUROC | `EXP-10` AUROC | `EXP-01` Avg Precision | `EXP-10` Avg Precision | `EXP-10` Sensitivity | `EXP-10` Specificity | `EXP-10` Precision | `EXP-10` Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NORM` | 959 | 0.9404 | **0.9422** | 0.9182 | **0.9188** | 0.8916 | 0.8427 | 0.8221 | 0.5514 |
| `MI` | 542 | 0.9163 | **0.9228** | 0.8182 | **0.8350** | 0.7196 | 0.9247 | 0.7647 | 0.2359 |
| `ISCHEMIA` | 240 | 0.9423 | **0.9453** | 0.6972 | **0.7354** | 0.6500 | 0.9668 | 0.7123 | 0.4136 |
| `STTC` | 269 | 0.8975 | **0.9051** | 0.5661 | **0.6039** | 0.6877 | 0.9105 | 0.5256 | 0.3975 |
| `BBB` | 226 | 0.9880 | **0.9899** | 0.9257 | **0.9411** | 0.8186 | 0.9916 | 0.9204 | 0.6910 |
| `OTHER_CD` | 320 | 0.8627 | **0.8809** | 0.6586 | **0.6957** | 0.6188 | 0.9444 | 0.6622 | 0.4387 |
| `HYP` | 252 | **0.8944** | 0.8855 | 0.6373 | **0.6384** | 0.6587 | 0.9177 | 0.5171 | 0.2707 |
| **Macro** | — | 0.9202 | **0.9245** | 0.7459 | **0.7669** | — | — | — | — |

## 5. Run Provenance

- Shipped best bundle: `models/bundle.pt` (`sha256: 93be22925d9d22d243641be7b11f540eab5085664c83871846b3d0e47866e0df`)
- Training MLflow run ID (`EXP-10`): `335cc97208d043859d6bee1146c86d0f`
- Validation MLflow run ID (`EXP-10`): `8a0160f16fba4751a23f3caa51f4a60a`
- Held-out test MLflow run ID (`EXP-10`): `22230ec5b3f44839a2c43d8e2a6f3350`
- Full raw Kaggle artifacts (`bundle.pt`, `test.json`, `validation.json`, `train.jsonl`, and MLflow SQLite stores) are archived on the `artifacts` branch.
