# Dataset and Preprocessing

VitraPulse trains and evaluates all models on **PTB-XL 1.0.3** (`prinintya/ptbxl-103`).

## 1. Source Data and Splits

- **Total records**: 21,799 12-lead ECGs from 18,869 patients.
- **Official split policy**: Patient-disjoint `strat_fold` (folds 1–8 train, fold 9 validation, fold 10 held-out test).
- **Signal source**: Native 100 Hz WFDB pairs (`filename_lr`, 10 seconds, 1,000 samples per lead, physical mV).

| Split | Folds | Raw ECGs | Label-Eligible ECGs | Supervised ECGs (`100hz-v2`) | Retained Patients |
|---|---|---:|---:|---:|---:|
| Train | 1–8 | 17,418 | 16,947 | 16,946 | 14,716 |
| Validation | 9 | 2,183 | 2,132 | 2,132 | 1,905 |
| Test | 10 | 2,198 | 2,135 | 2,135 | 1,861 |
| **Total** | **1–10** | **21,799** | **21,214** | **21,213** | **18,482** |

## 2. Diagnostic Label Mapping (`v1`)

Statements with `diagnostic == 1` in `scp_statements.csv` map to seven ordered binary targets:

| Order | Target | Diagnostic Statement Rule | Train Positives | Val Positives | Test Positives |
|---:|---|---|---:|---:|---:|
| 1 | `NORM` | Class `NORM` | 7,574 | 950 | 959 |
| 2 | `MI` | Class `MI` (including injury statements) | 4,326 | 535 | 542 |
| 3 | `ISCHEMIA` | Class `STTC` with subclass `ISC_`, `ISCA`, or `ISCI` | 1,930 | 249 | 240 |
| 4 | `STTC` | All remaining subclasses of `STTC` | 2,226 | 277 | 269 |
| 5 | `BBB` | Class `CD` with subclass `IRBBB`, `CRBBB`, `ILBBB`, or `CLBBB` | 1,786 | 224 | 226 |
| 6 | `OTHER_CD` | All remaining subclasses of `CD` | 2,520 | 320 | 320 |
| 7 | `HYP` | Class `HYP` | 2,075 | 264 | 252 |

### Label Filtering and Audit Rules

- Any supporting code with likelihood `> 0` sets that target to `1`.
- If a listed target only has likelihood `0`, it is masked as skipped.
- Records with both `NORM` and another target code stay labeled and flagged (`414` retained records: `331` train, `36` validation, `47` test).
- In `100hz-v2`, **585 records** are excluded before splitting so every retained ECG has a complete 7-target mask:
  - `411` with no mapped diagnostic statement
  - `13` with only unknown likelihood (`0`)
  - `161` with partially masked labels (these were kept in `100hz-v1` with masks, then excluded in `100hz-v2`)

## 3. Waveform Preparation (`v1`) and Quality Gating

The shared function `vitrapulse.signals.prepare_signal` processes both training data and clinical uploads:

1. **Canonical lead order**: Matches names to `I, II, III, aVR, aVL, aVF, V1–V6`.
2. **Unit conversion**: Scales `V`, `mV`, and `uV` into physical `mV` (`float32`), without deleting the original raw upload.
3. **Duration and rate**: Expects 10 seconds at `100 Hz` (`[12, 1000]`). Optional `500 Hz` uploads resample to `100 Hz` via `resample_poly(..., 1, 5)`, but the worker routes `500 Hz` uploads to `manual_review` until device-validated.
4. **Quality flags**:
   - Blocking (`manual_review`): `missing_samples`, `constant_lead`, `missing_lead`, `duplicate_lead`, `unexpected_lead`, `unsupported_rate`, `unsupported_duration`, `channel_skew`, `uncalibrated_lead`, `unknown_unit`, `nonfinite_mv`.
   - Non-blocking (kept and flagged): `possible_clipping` (5+ consecutive samples at min or max extreme).
5. **PTB-XL `100hz-v2` outcome**:
   - `1` training record (`ecg_id=12722`, `V5` `constant_lead`) is routed to `manual_review` and excluded from `signals.f32`.
   - `202` records have `possible_clipping` and are retained.
   - Final matrix: `signals.f32` (`<f4`, shape `[21213, 12, 1000]`, `normalization = "none"`).

## 4. Optional Features and Signal Transforms Tested

- **Demographics (`ptbxl-age-sex-v1.json`)**: Used in `EXP-02`. Extracts `age` (capped at `90`, ages `2–90` across all `21,213` ECGs) and binary `sex` (`10,173` vs `11,040`). `age_z` is standardized using the training split mean and standard deviation only.
- **Lead RMS scaling (`EXP-03`)**: Divides each lead by its training-set root-mean-square voltage (`rms_mv`).
- **Low-pass filter (`EXP-04`)**: Zero-phase 4th-order Butterworth low-pass filter (`cutoff_hz = 40.0` at `100 Hz`).
- **Noise augmentation (`EXP-05`)**: Training-only perturbation (`p = 0.5`) adding random baseline sine drift (`0.15–0.35 Hz`, max `±0.08 mV`) and Gaussian noise (`std = 0.01 mV`).

## 5. Build Commands

```bash
uv run --locked python -m vitrapulse.ptbxl --dataset-root /path/to/ptbxl-1.0.3
uv run --locked python -m vitrapulse.label_audit --dataset-root /path/to/ptbxl-1.0.3
uv run --locked python -m vitrapulse.preprocess --dataset-root /path/to/ptbxl-1.0.3
uv run --locked python -m vitrapulse.demographics \
  --metadata-csv /path/to/ptbxl-1.0.3/ptbxl_database.csv \
  --dataset data/processed/ptbxl-1.0.3/100hz-v2 \
  --output data/processed/ptbxl-1.0.3/100hz-v2/ptbxl-age-sex-v1.json
```
