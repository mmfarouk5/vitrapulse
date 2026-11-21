CREATE TABLE IF NOT EXISTS vp_explanations (
    job_id uuid NOT NULL REFERENCES vp_results (job_id),
    target text NOT NULL,
    method text NOT NULL,
    metadata jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (job_id, target, method, metadata)
);
