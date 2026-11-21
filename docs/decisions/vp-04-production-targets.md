# VP-04 Egypt deployment decision record

**Decision status** Draft. Production promotion requires signed decisions and release evidence. Record the exact scope, target or rule, named approver, decision date and evidence link for each decision.

[Notion task](https://app.notion.com/p/41db4bc696598156a33bedb9808a286c) · [Approved system design](https://chatgpt.com/library?file_id=libfile_c279a54d91ac81919ff2ae654a07b7d9&account_id=personal) · [VP-22 capacity and recovery verification](https://app.notion.com/p/41db4bc696598128967be79402f69508) · [VP-24 production checklist and release handover](https://app.notion.com/p/41db4bc6965981768331ca626708b705)

## Privacy decisions

The hospital privacy owner confirms the approved provider, region and cross-border handling per data class. For each class, record when retention starts, the retention period, exceptions and backup expiry. Specify who can request, approve and verify deletion, and how deletion reaches versions, backups, and downstream copies. Record allowed roles, access purpose, access review and audit evidence.

| Data to cover | Hosting scope to confirm | Retention and deletion to confirm | Access to confirm |
| --- | --- | --- | --- |
| Original ECG waveform, headers and object versions | Private object store, replicas, backup and recovery copies | Versions and snapshots, including expiry after authorized deletion | Recording-level patient and clinician access, service role scope |
| Hospital identity mappings | Restricted identity store, replicas and backups | Link removal, retention exceptions and restoration handling | Named identity roles and audited emergency access |
| Recording and job metadata, scores, model provenance and explanation overlays | Run databases, derived artifact stores, queue and dead-letter stores | Derived artifacts, pending jobs and purge propagation | Recording-level authorization and clinician-only scores and overlays |
| Signed reviews, corrections and EHR delivery receipts | Review and audit stores, hospital endpoint and recovery copies | Signed history, receipts and hospital-side responsibility | Patient access to signed findings, authorized clinical access and delivery identity |
| Audit events, logs, traces and metrics | Telemetry provider, export destinations, support and backups | Audit retention, deletion and export expiry | Operations and audit roles, including support access |

Status for all rows is pending hospital privacy-owner sign-off. Apply the project contract for separate restricted identity storage, per-recording authorization, encrypted transit and storage, and operational logs free of waveform samples, patient identifiers, tokens and report text.

## Service and recovery decisions

| Decision to record | Accountable roles | Measurement and sign-off evidence |
| --- | --- | --- |
| Expected ECGs per day, sustainable and peak arrivals per minute, concurrent submissions, and peak duration | Product and operations | Approve one representative workload and its hardware and environment. Capture backlog and errors when load exceeds the sustained rate. |
| Durable intake latency | Product and operations | Choose the target percentile and time limit from receipt of a valid recording request to durable `202` acknowledgment, plus the measurement window and allowed error rate. |
| Time to saved result | Product and operations | Choose the target percentile and time limit from durable acknowledgment to committed inference result, including queue wait. Record queue age and count failed jobs. |
| Cost limits | Product and operations | Agree currency, monthly cap and cost per 1,000 ECGs under the approved workload. Document included compute, storage, network and observability costs. |
| Recovery time objective (RTO) | Operations and project owner | Set the maximum incident-to-restored-service duration under a named failure scenario. Verify intake, inference and delivery, then confirm the restored report and waveform checksum. |
| Recovery point objective (RPO) | Operations and project owner with hospital privacy owner | Set the maximum acceptable data loss as a time window and expected event count for acknowledged recordings, jobs, signed reviews and receipts. Compare verified restores of database and object versions with known pre-failure state. |

All target values and named sign-offs are pending. Record p50, p95, and p99 latency, measured results and the tested failure scenario in VP-22.

## Rollback and release decisions

| Decision to record | Accountable role | Evidence required |
| --- | --- | --- |
| Set measurable technical rollback triggers, their observation windows and who declares rollback. Review intake failures, queue age, failed deliveries and integrity failures. | Operations lead | Approved trigger table, named incident commander and backup, runbook and staging rehearsal. |
| Define which clinical safety incidents require a pause or rollback, who can invoke it and who authorizes resumption. | Clinical lead | Approved clinical trigger and communication procedure with a named responder and backup. |
| Name the production release approver and identify the candidate and last stable image, preprocessing, model and thresholds. | Project owner | Dated release approval and timed rollback of the full package. Evidence that completed and queued jobs retain their assigned package versions. |

## Production checklist handoff

- [ ] Hospital privacy owner signs rules for every covered data class.
- [ ] Product and operations approve the service and cost limits. Operations and the project owner confirm recovery targets with the hospital privacy owner.
- [ ] Technical and clinical incident owners approve triggers and the rollback rehearsal records elapsed time and job-version behavior.
- [ ] Record the named approver, attach VP-22 capacity and recovery evidence, and link this decision record from the VP-24 release handover before production promotion.
