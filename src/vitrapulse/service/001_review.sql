CREATE TABLE app_user (
    id uuid PRIMARY KEY, role text NOT NULL CHECK(role IN ('patient','doctor')),
    token_hash text UNIQUE NOT NULL
);
CREATE TABLE patient_profile (user_id uuid PRIMARY KEY REFERENCES app_user);
CREATE TABLE doctor_assignment (
    patient_id uuid PRIMARY KEY REFERENCES patient_profile(user_id),
    doctor_id uuid NOT NULL REFERENCES app_user
);
CREATE TABLE model_version (id text PRIMARY KEY, created_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE recording (
    id uuid PRIMARY KEY, patient_id uuid NOT NULL REFERENCES patient_profile(user_id),
    upload_key uuid NOT NULL, format text NOT NULL, files jsonb NOT NULL,
    request_id uuid NOT NULL, model_id text NOT NULL REFERENCES model_version,
    state text NOT NULL CHECK(state IN ('uploading','queued','scored','manual_review','failed','paused')),
    reason text, quality jsonb NOT NULL DEFAULT '[]',
    created_at timestamptz NOT NULL DEFAULT now(), UNIQUE(patient_id, upload_key)
);
CREATE TABLE inference_job (
    recording_id uuid REFERENCES recording, model_id text REFERENCES model_version,
    done boolean NOT NULL DEFAULT false, PRIMARY KEY(recording_id, model_id)
);
CREATE TABLE prediction (
    id uuid PRIMARY KEY, recording_id uuid NOT NULL REFERENCES recording,
    model_id text NOT NULL REFERENCES model_version, scores jsonb NOT NULL, thresholds jsonb NOT NULL,
    UNIQUE(recording_id, model_id)
);
CREATE TABLE review (
    recording_id uuid PRIMARY KEY REFERENCES recording, doctor_id uuid NOT NULL REFERENCES app_user,
    findings text NOT NULL DEFAULT '', repeat_requested boolean NOT NULL DEFAULT false
);
CREATE TABLE signed_report (
    recording_id uuid NOT NULL REFERENCES recording, version integer NOT NULL CHECK(version > 0),
    author uuid NOT NULL REFERENCES app_user, findings text NOT NULL,
    signed_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY(recording_id, version)
);
CREATE FUNCTION protect_signed_report() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Signed reports are immutable';
END;
$$;
CREATE TRIGGER protect_report BEFORE UPDATE OR DELETE ON signed_report
FOR EACH ROW EXECUTE FUNCTION protect_signed_report();
CREATE TABLE explanation (
    prediction_id uuid REFERENCES prediction, target text NOT NULL, model_id text NOT NULL REFERENCES model_version,
    method_version text NOT NULL, reference_signal text NOT NULL, result jsonb NOT NULL,
    PRIMARY KEY(prediction_id,target,method_version,reference_signal)
);
CREATE TABLE audit_event (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, actor_id uuid REFERENCES app_user,
    recording_id uuid REFERENCES recording, action text NOT NULL, at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX recording_patient ON recording(patient_id,created_at);
CREATE INDEX doctor_cases ON doctor_assignment(doctor_id);
