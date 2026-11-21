CREATE TABLE IF NOT EXISTS vp_hospital_identity (
    patient_ref text NOT NULL,
    site text NOT NULL,
    fhir_subject text NOT NULL,
    PRIMARY KEY (patient_ref, site)
);
