# PTB-XL seven-label class-distribution report

## Scope

This report measures class imbalance in the model-ready, quality-validated PTB-XL arrays used by VP-02. Counts come from target masks and targets in the processed artifact, not from the earlier metadata-only population.

- Sampling rate: 100 Hz
- Label order: `NORM, MI, ISCHEMIA, STTC, BBB, OTHER_CD, HYP`
- Processed manifest SHA-256: `e09d95816ed42805072e3df2ff1cec1390fc9c6d77ef325a499c98ed0f266abd`
- Processed target SHA-256: `4a799873994b930de2052e6934874d08047e0a79766620f820a1b90d0f94cddb`

## Executive summary

- Training records: 17,071
- Most frequent training label: **NORM** (7,262 positives; 43.39% prevalence)
- Least frequent training label: **BBB** (1,815 positives; 10.63% prevalence)
- Most-to-least positive support ratio: **4.00:1**
- Masked training label cells: 459; these are excluded from both positive and negative counts.
- Mean positive labels per training ECG: 1.308
- Training label density: 18.69%

The evidence confirms meaningful class imbalance. It does not by itself select class weights, resampling, focal loss, or thresholds; those choices must be compared on the fixed validation split and evaluated per label.

## Measurement definitions

- **Positive:** target is 1 and its mask is observed.
- **Negative:** target is 0 and its mask is observed.
- **Masked:** unknown or conflicting target; never counted as negative.
- **Prevalence:** positive / (positive + negative).
- **Negative:positive:** observed negatives per observed positive.
- **Cardinality:** mean number of observed positive labels per ECG.
- **Density:** cardinality divided by seven target labels.

## Training distribution

Records: 17,071

| Class | Positive | Negative | Masked | Prevalence | Negative:positive | Relative prevalence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| NORM | 7,262 | 9,476 | 333 | 43.39% | 1.30:1 | ████████████████████ |
| MI | 4,378 | 12,693 | 0 | 25.65% | 2.90:1 | ████████████░░░░░░░░ |
| ISCHEMIA | 1,968 | 15,103 | 0 | 11.53% | 7.67:1 | █████░░░░░░░░░░░░░░░ |
| STTC | 2,226 | 14,719 | 126 | 13.14% | 6.61:1 | ██████░░░░░░░░░░░░░░ |
| BBB | 1,815 | 15,256 | 0 | 10.63% | 8.41:1 | █████░░░░░░░░░░░░░░░ |
| OTHER_CD | 2,564 | 14,507 | 0 | 15.02% | 5.66:1 | ███████░░░░░░░░░░░░░ |
| HYP | 2,119 | 14,952 | 0 | 12.41% | 7.06:1 | ██████░░░░░░░░░░░░░░ |

## Validation distribution

Records: 2,145

| Class | Positive | Negative | Masked | Prevalence | Negative:positive | Relative prevalence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| NORM | 918 | 1,190 | 37 | 43.55% | 1.30:1 | ████████████████████ |
| MI | 540 | 1,605 | 0 | 25.17% | 2.97:1 | ████████████░░░░░░░░ |
| ISCHEMIA | 250 | 1,895 | 0 | 11.66% | 7.58:1 | █████░░░░░░░░░░░░░░░ |
| STTC | 277 | 1,855 | 13 | 12.99% | 6.70:1 | ██████░░░░░░░░░░░░░░ |
| BBB | 227 | 1,918 | 0 | 10.58% | 8.45:1 | █████░░░░░░░░░░░░░░░ |
| OTHER_CD | 323 | 1,822 | 0 | 15.06% | 5.64:1 | ███████░░░░░░░░░░░░░ |
| HYP | 268 | 1,877 | 0 | 12.49% | 7.00:1 | ██████░░░░░░░░░░░░░░ |

## Final-test distribution

Records: 2,157

| Class | Positive | Negative | Masked | Prevalence | Negative:positive | Relative prevalence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| NORM | 916 | 1,194 | 47 | 43.41% | 1.30:1 | ████████████████████ |
| MI | 550 | 1,607 | 0 | 25.50% | 2.92:1 | ████████████░░░░░░░░ |
| ISCHEMIA | 248 | 1,909 | 0 | 11.50% | 7.70:1 | █████░░░░░░░░░░░░░░░ |
| STTC | 269 | 1,866 | 22 | 12.60% | 6.94:1 | ██████░░░░░░░░░░░░░░ |
| BBB | 228 | 1,929 | 0 | 10.57% | 8.46:1 | █████░░░░░░░░░░░░░░░ |
| OTHER_CD | 326 | 1,831 | 0 | 15.11% | 5.62:1 | ███████░░░░░░░░░░░░░ |
| HYP | 262 | 1,895 | 0 | 12.15% | 7.23:1 | ██████░░░░░░░░░░░░░░ |

## Overall processed distribution

Records: 21,373

| Class | Positive | Negative | Masked | Prevalence | Negative:positive | Relative prevalence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| NORM | 9,096 | 11,860 | 417 | 43.41% | 1.30:1 | ████████████████████ |
| MI | 5,468 | 15,905 | 0 | 25.58% | 2.91:1 | ████████████░░░░░░░░ |
| ISCHEMIA | 2,466 | 18,907 | 0 | 11.54% | 7.67:1 | █████░░░░░░░░░░░░░░░ |
| STTC | 2,772 | 18,440 | 161 | 13.07% | 6.65:1 | ██████░░░░░░░░░░░░░░ |
| BBB | 2,270 | 19,103 | 0 | 10.62% | 8.42:1 | █████░░░░░░░░░░░░░░░ |
| OTHER_CD | 3,213 | 18,160 | 0 | 15.03% | 5.65:1 | ███████░░░░░░░░░░░░░ |
| HYP | 2,649 | 18,724 | 0 | 12.39% | 7.07:1 | ██████░░░░░░░░░░░░░░ |

## Multi-label cardinality

Training split distribution of the number of observed positive labels per ECG:

| Positive labels per ECG | ECG count | Share |
| ---: | ---: | ---: |
| 1 | 13,095 | 76.71% |
| 2 | 2,876 | 16.85% |
| 3 | 923 | 5.41% |
| 4 | 169 | 0.99% |
| 5 | 8 | 0.05% |

## Modeling implications for VP-02

- Use masked binary loss so unknown/conflicting cells contribute no loss.
- Report per-label AUROC and Macro-AUROC; aggregate metrics alone can hide weak performance on lower-support classes.
- Estimate any class weights from the training split only.
- Select weighting, sampling, loss, and thresholds with validation data; do not use the final-test split for those decisions.
- Keep the unmodified distribution as the baseline when comparing imbalance mitigations.
