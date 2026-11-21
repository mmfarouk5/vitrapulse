# VitraPulse staging and recovery

Provision a disposable or approved PostgreSQL environment, an identity database with a separate login and connection policy, a private versioned S3 bucket with all four public-access-block controls and SSE-KMS, and two encrypted SQS queues. Set the queue visibility period above the measured worker transaction time and set native redrive for malformed messages. Configure HTTPS at the ingress, object storage, queue, OIDC, FHIR and trace collector endpoints. Use separate service identities for API, publisher, worker and delivery. The delivery identity alone needs the hospital identity database and FHIR credentials. Use a migration owner and grant runtime identities only the SQL operations their components use. Grant audit readers to the approved restricted group and make writers insert-only. Configure PostgreSQL TLS with `sslmode=verify-full`.

Keep the service environment files and all credentials outside Git with access restricted to the deployment identity. The API environment takes `VP_DATABASE_DSN`, `VP_WAVEFORM_BUCKET`, `VP_WAVEFORM_KMS_KEY`, `VP_PUBLIC_ORIGIN`, and the three `VP_OIDC_ISSUER`, `VP_OIDC_AUDIENCE`, and `VP_OIDC_JWKS_URL` settings. The secure ingress provides the signed session in a Secure, HttpOnly, SameSite cookie named `__Host-vitrapulse` or via a bearer access token. Claims carry trusted `sub`, `site`, `role`, and `patient_refs`. The publisher and worker additionally require `VP_INFERENCE_QUEUE_URL`. The worker takes `VP_FAILED_QUEUE_URL` and enables the all-leads-flat repeat rule with the approved `VP_REPEAT_RULE_APPROVAL` reference. Delivery additionally requires `VP_IDENTITY_DSN`, `VP_FHIR_PROFILE_FILE`, `VP_FHIR_BASE_URL`, and a protected `VP_FHIR_TOKEN`. Restrict the FHIR service profile to the approved hospital endpoint. Enable clinician overlays using a build with `VP_WITH_EXPLANATIONS=1` and `VP_ENABLE_EXPLANATIONS=1`.

The compose deployment reads the image and package digests from an approved release environment file. Stage verified package files in subdirectories named by digest and retain previously assigned packages for queued jobs. Configure `VP_PACKAGE_HOST_DIR` and the four service environment file paths in the staging environment. Point `VP_FHIR_PROFILE_HOST` at the approved hospital profile to bind it read-only for the delivery component. Apply database migrations from the reviewed package before starting the stack.

```bash
uv run --locked vitrapulse-service migrate
uv run --locked vitrapulse-service migrate-identity
docker build --build-arg VP_GIT_COMMIT="$(git rev-parse HEAD)" -t vitrapulse:staging .
docker compose --env-file "$vp_staging_env" --env-file "$vp_active_env" -f deploy/compose.yaml up -d
curl --fail https://"$vp_staging_host"/ready
```

The staging stack starts the API, worker and publisher. Add `--profile hospital-delivery` only for an active staging release with a permitted endpoint. API readiness verifies the outbox schema and private versioned waveform storage. Worker readiness records a heartbeat after startup verifies the package and while the worker can reach durable intake dependencies. Capture the image digest, manifest digest, Git revision and synthetic test output in the staging evidence.

## Staging probe or queue delay

Operations checks the external HTTPS readiness probe, then the oldest queued job age, pending publications, failed job queue and worker heartbeat. Compare the release marker and use the affected correlation UUID as the trace ID in the configured OTLP backend. Inspect the span duration for intake, publication, inference, and delivery. Recover the failed dependency or restart the affected service using its assigned package. Escalate persistent failures to the platform on-call.

Scrape the authenticated API `/metrics` route with an operations credential and import the dashboard. Run the blackbox module from an independent network and add the authorized HTTPS readiness URL as the `vitrapulse-staging` probe. Set queue and delivery thresholds from approved limits. Connect approved service alert routes to operations. Clinical alerts follow the VP-03 care-team escalation procedure. Mark releases in the dashboard from `release_start` log events.

## Hospital delivery

Operations checks for an approved hospital profile and any pending predecessor. Compare an uncertain send using the stable DiagnosticReport ID and its signed review identifier. The process records a reconciled receipt when the hospital already applied that version. Escalate amendment conflicts to the hospital integration owner. Clinicians use the signed correction workflow.

## Capacity and backup recovery

Warm the verified worker with a synthetic request before collecting measurements. Run the same approved workload at the planned concurrency, then increase load to the first missed target. Change one setting and repeat. Save the report alongside queue age, CPU and memory series. Use the agreed hardware and cost assumptions for both runs.

Create the backup of the authorized staging database using `pg_dump --format=custom` with the connection configured outside the command line. Keep the versioned S3 objects available to the isolated restore environment. Compare the latest signed report and its object checksum with the original and record elapsed time and data loss against VP-04 targets. For the incident exercise, an operations teammate stops the staging worker, receives the configured synthetic or delayed-queue alert, follows this runbook, and records recovery.

## Rollback and handover

Use the approved trigger from the release manifest. Apply the generated `rollback.env` with the same staging environment and Compose file. That switches the image and the model package containing preprocessing and thresholds together. Verify `/ready` and the worker heartbeat. Compare the assigned digest in a completed job and a queued job loaded before the switch. Keep the previous and current package directories mounted until assigned work has cleared. Record start and end time, incident owner, trace evidence, and release approval.

A second teammate starts from the reviewed tag, verifies the exact data and package manifest digests, and follows the README with the authorized MLflow run, rejected experiments and staging evidence. Only the active release has the delivery environment and identity. Shadow experiments use an authorized copied workload and publish aggregate comparison output.
