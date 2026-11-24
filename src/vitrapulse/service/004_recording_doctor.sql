ALTER TABLE recording ADD COLUMN doctor_id uuid REFERENCES app_user;
