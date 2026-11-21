# VP-07 preprocessing review

**Decision status** Candidate settings. The clinical lead and signal engineer must sign off before preprocessing selection. The current quality policy allows zero severity-based exclusions.

[Notion task](https://app.notion.com/p/41db4bc6965981d89515fa7ea56c3e44) · [VP-02 candidate target rules](vp-02-ecg-label-rules.md) · [PhysioNet PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)

## Candidate settings

| Sample rate | Shape | Baseline-wander cutoff | Upper band-pass cutoff |
| --- | --- | --- | --- |
| 100 Hz | 12 × 1,000 | 0.5 Hz | 40 Hz |
| 500 Hz | 12 × 5,000 | 0.5 Hz | 100 Hz |

Both rates use a Butterworth band-pass with a design order of 2, second-order sections, forward/backward filtering and one second of odd padding. The lower cutoff suppresses baseline wander. The table lists the single-pass design cutoffs. Forward/backward filtering changes the effective response. Raw reads preserve WFDB's physical mV. The filtered and quality-screened variants share the filter. [SciPy Butterworth design](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html) · [SciPy forward/backward filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html)

The comparison fits one mean and population standard deviation per lead, rate, and variant on the retained training patients. A constant lead uses a scale of 1 mV. Validation uses the same coefficients. The comparison reports baseline RMS from power above 0 Hz through 0.5 Hz and high-frequency RMS from 25 Hz through each rate's Nyquist frequency. Use these measurements with the paired traces when judging the candidate settings.

## Quality rules

| Flag | Candidate waveform criterion |
| --- | --- |
| Possible lead-off | A continuous zero run of at least 0.5 seconds on a lead. |
| Possible clipping | A nonflat lead reaches its maximum or minimum at or beyond ±2.5 mV and stays there for at least 40 ms. |
| Flat signal | A lead's full-trace peak-to-peak range is at most 0.005 mV. |
| Possible noise | At least 0.025 mV RMS and at least 35% of non-DC power in frequencies from 25 Hz to Nyquist. |
| All leads flat | All 12 leads satisfy the flat-signal rule at either rate. Pending review as a possible severe exclusion. |

The report retains source electrodes, static noise, burst noise and baseline-drift annotations alongside signal-derived flags. A corrupt waveform or a broken checksum fails the build. The quality-screened cohort would exclude both rates together if an approved severe rule applied. The report records affected ECG IDs, the reason, and known positive, known negative and unknown counts for each class and split.

## PTB-XL comparison

The full release run verified both rates for 21,799 ECGs. The three variants each had 17,073 training, 2,145 validation, and 2,157 test recordings under the candidate target policy. The quality scan imposed zero exclusions. The preprocessing manifest SHA-256 was `b1935771280ab3c0eb267c79803e7baa314f1b0f10bb8cc73b48496d0971782d`.

| Rate and split | Raw baseline RMS (mV) | Filtered baseline RMS (mV) | Raw high-frequency RMS (mV) | Filtered high-frequency RMS (mV) |
| --- | ---: | ---: | ---: | ---: |
| 100 Hz train | 0.08819 | 0.02852 | 0.03741 | 0.03420 |
| 100 Hz validation | 0.10187 | 0.02771 | 0.03704 | 0.03384 |
| 500 Hz train | 0.09225 | 0.02626 | 0.04770 | 0.04099 |
| 500 Hz validation | 0.10577 | 0.02711 | 0.04015 | 0.03858 |

The retained training ECG 12722 triggered the flat-signal flag on V5 and the possible lead-off flag on V4, V5 and V6 at both rates. On its 100 Hz trace, the candidate filter extends first-sample spikes into visible edge transients. At 20 ms the filtered signal differs from raw by 4.12 mV on V4 and 1.06 mV on V6. Review this example when deciding whether to change padding or apply a severity rule. The review command generates paired overlays for this ECG and other detected conditions.

## Review and sign-off

Use the preprocessing commands in the [README](../../README.md#compare-ecg-preprocessing) to produce and load the versioned variants, comparison and paired overlays.

| Owner | Decision to record | Status |
| --- | --- | --- |
| Clinical lead | Review raw and filtered traces at both rates, including ST/T morphology and trace edges. Confirm which severity rules justify exclusion. | Pending |
| Signal engineer | Review the rate-specific filter response, padding and flags. Confirm the severe rule and its effect on cohort composition. | Pending |

Record both names, dates, the preprocessing manifest hash and the decision link before selecting the settings or enabling an exclusion.
