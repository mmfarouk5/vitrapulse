CREATE TABLE IF NOT EXISTS vp_recordings (
    id uuid PRIMARY KEY,
    job_id uuid NOT NULL UNIQUE,
    owner_sub text NOT NULL,
    patient_ref text NOT NULL,
    site text NOT NULL,
    device text NOT NULL,
    captured_at timestamptz NOT NULL,
    idempotency_key text NOT NULL,
    payload_sha256 text NOT NULL,
    waveform_sha256 text NOT NULL,
    object_key text NOT NULL UNIQUE,
    object_version text,
    release_sha256 text NOT NULL,
    correlation_id uuid NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    reconcile_after timestamptz NOT NULL DEFAULT now(),
    UNIQUE (owner_sub, idempotency_key)
);

CREATE TABLE IF NOT EXISTS vp_jobs (
    id uuid PRIMARY KEY REFERENCES vp_recordings (job_id),
    recording_id uuid NOT NULL UNIQUE REFERENCES vp_recordings (id),
    state text NOT NULL CHECK (state IN ('queued', 'complete', 'repeat_requested', 'failed')),
    queued_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    failure_code text
);

CREATE TABLE IF NOT EXISTS vp_outbox (
    job_id uuid PRIMARY KEY REFERENCES vp_jobs (id),
    published_at timestamptz
);

CREATE TABLE IF NOT EXISTS vp_results (
    job_id uuid PRIMARY KEY REFERENCES vp_jobs (id),
    package_sha256 text NOT NULL,
    package_version text NOT NULL,
    scores jsonb NOT NULL,
    flags jsonb NOT NULL,
    thresholds jsonb NOT NULL,
    quality jsonb NOT NULL,
    signal_rms_mv double precision NOT NULL,
    saved_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS vp_reviews (
    id uuid PRIMARY KEY,
    recording_id uuid NOT NULL REFERENCES vp_recordings (id),
    version integer NOT NULL CHECK (version >= 1),
    prior_id uuid REFERENCES vp_reviews (id),
    reviewer_sub text NOT NULL,
    findings jsonb NOT NULL,
    signed_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (recording_id, version),
    CHECK ((version = 1) = (prior_id IS NULL))
);

CREATE TABLE IF NOT EXISTS vp_deliveries (
    review_id uuid PRIMARY KEY REFERENCES vp_reviews (id),
    report_id uuid NOT NULL,
    attempts integer NOT NULL DEFAULT 0,
    next_attempt_at timestamptz NOT NULL DEFAULT now(),
    receipt jsonb,
    delivered_at timestamptz
);

CREATE TABLE IF NOT EXISTS vp_audit (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    happened_at timestamptz NOT NULL DEFAULT now(),
    action text NOT NULL,
    subject text NOT NULL,
    recording_id uuid,
    allowed boolean NOT NULL
);
