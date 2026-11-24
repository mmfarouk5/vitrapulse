# T20 supervised pilot review

**Disposition: awaiting clinical review.** Record the site, review date, device make/model, firmware, export format, reader version and frozen bundle digest for each decision. The clinical lead owns the go/no-go decision.

| Review item | Evidence to collect | Current status |
| --- | --- | --- |
| Device qualification | For each intended profile, compare a de-identified export to the device reference for lead identity, polarity, timing, units, scale and duration. Confirm the original display and scoring/manual routing. Record sample digest, discrepancies and reviewer. | Actual exports and reviewer required. 500 Hz scoring remains unqualified. |
| Thresholds and performance | Examine validation support, false negatives, false alerts and clinical cost by target. Record agreed rule, minimum acceptable performance, approver, date and bundle digest before evaluating fold 10. | Clinical decision outstanding. |
| Case review | Read the original waveform before revealing flags. Review correct and incorrect predictions, including their selected-logit overlays. Record agreement, affected lead/time, explanation defects and action. | Review packet command below. |
| Urgent cases and pause | Clinical lead records urgent criteria, responsible recipient, contact channel, acknowledgment deadline, fallback and who can pause/resume scoring. Rehearse a paused worker through manual review and release. | Local workflow exercises pause. Site policy and rehearsal outstanding. |
| Pilot decision | Record participating profiles, exclusions, supervision, dates, stop conditions, accountable lead and signed start/defer decision. | Awaiting site decision. |

## Review cases

In the PTB-XL validation index, ECGs 262, 295 and 558 have advisory clipping flags. ECGs 1595, 2264 and 2421 have NORM overlaps. For each one, use the original WFDB recording from its index row. Record whether noise or overlap actually changes interpretation. The quality flag is a prompt for review.

With the downloaded baseline bundle, generate the private case packet:

```sh
uv run python -m vitrapulse.validation_review --dataset "$PROCESSED" --bundle "$RUN/bundle.pt" --output "$RUN/doctor-review.json"
```

Counts use observed labels only. Each label has overall counts and separate quality groups. An ECG with multiple flags contributes to each applicable group. The packet selects up to two validation examples per target and category in index order. Empty categories have no examples. Keep completed case forms in the site's access-controlled review store.

## Supervised pilot report

Record the reporting window, device profile, bundle digest and total uploads. Count unique recordings within that cohort and record the follow-up cutoff.

| Measure | Calculation | Observations |
| --- | --- | --- |
| Doctor overrides | Record explicit accept/change decisions for each reviewed model finding. Report changed / adjudicated findings per target and count unadjudicated findings separately. | Awaiting supervised reviews |
| Processing failures | Recordings with worker state failed / cohort uploads. Separately count manual-review, paused and pending recordings. | Awaiting pilot uploads |
| Time to release | For released recordings, first signed report timestamp minus recording creation time. Report median, p95, number released and number pending. Amendments do not restart the clock. | Awaiting releases |

Record observed failures, clinical assessment, mitigation owner and the clinical lead's decision to continue, pause or end the pilot.

Run [the aggregate SQL report](../scripts/pilot-summary.sql) at the follow-up cutoff against a dedicated pilot database, with UTC `pilot_start`, exclusive `pilot_end` and the enrolled `model_digest`. The query counts each recording once and uses the first signed version. Record overrides separately on the adjudication form, since the service stores narrative findings without a structured per-target override decision.

The PostgreSQL 16 fixture check used three uploads, one failed worker, one paused recording and one released report with a later amendment. The query returned one failure out of three, two pending releases and five minutes for both release-time percentiles.

Three real validation cases have a selected MI-logit explanation from the frozen baseline. ECG 8 is a missed PTB-XL positive, ECG 28 is a false alert and ECG 152 is a correctly flagged positive. The private download directory `artifacts/t18-baseline/1/` includes `mi-fn-overlay.json.gz`, `mi-fp-overlay.json.gz` and `mi-tp-overlay.json.gz`. Each identifies the original WFDB path and carries 12 lead-aligned attribution series of 1,000 values. Clinical interpretation of these cases is pending.

### Case worksheet

PTB-XL marks validation ECGs 8, 26 and 47 with static noise. Read their original 100 Hz recordings alongside the clipping and overlap cases above. ECG 8 also has a missed-MI overlay. For each case, record the case ID, reviewer and date, waveform-only finding, noise location and effect on readability. Then reveal the model call and record agreement, any missed or false finding, and whether the overlay matches the relevant lead and time. Keep these retrospective decisions separate from pilot measurements.

### Completing the pilot report

Copy the [blank adjudication sheet](pilot-adjudication.csv) into the site's private review store for each reporting cohort. Enter one row per scored recording, including recordings awaiting review, and reconcile those IDs with the scored cohort at cutoff. Use the internal recording ID. For each target record the assigned doctor's explicit decision on the model's positive or negative call: `accept` or `change`. Leave unreviewed cells empty. Recordings without scores contribute to the upload and failure report only.

Run the following alongside the SQL summary and attach the aggregate output to the report. A blank fraction means no decisions were recorded for that target.

```sh
uv run python -m vitrapulse.pilot_overrides "$PRIVATE_PILOT_DIR/adjudication.csv"
```

Record the cohort dates, cutoff, enrolled profile and digest with both outputs. Document the clinical lead's agreed performance limits and urgent routing, named pause/resume delegates, site rehearsal result and signed pilot disposition in the private report. Pilot authorization is pending.
