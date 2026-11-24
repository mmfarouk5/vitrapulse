ALTER TABLE app_user ALTER COLUMN token_hash DROP NOT NULL;

CREATE TABLE account_credentials (
    user_id uuid PRIMARY KEY REFERENCES app_user ON DELETE CASCADE,
    email text UNIQUE NOT NULL,
    password_salt bytea NOT NULL,
    password_hash bytea NOT NULL
);

CREATE TABLE doctor_invitation (
    token_hash text PRIMARY KEY,
    email text NOT NULL,
    expires_at timestamptz NOT NULL DEFAULT now() + interval '48 hours'
);

CREATE TABLE account_session (
    token_hash text PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES app_user ON DELETE CASCADE,
    expires_at timestamptz NOT NULL
);
CREATE INDEX account_session_expiration ON account_session(expires_at);

CREATE TABLE auth_attempt (
    source text NOT NULL,
    action text NOT NULL,
    attempts integer NOT NULL,
    resets_at timestamptz NOT NULL,
    PRIMARY KEY(source, action)
);
CREATE INDEX auth_attempt_expiration ON auth_attempt(resets_at);
