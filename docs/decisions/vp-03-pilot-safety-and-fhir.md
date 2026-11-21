# VP-03 pilot safety and hospital report rules

**Decision status** Draft for the clinical and hospital leads. Clinical pilot blocked pending both approvals and the staging evidence in VP-23.

[Notion task](https://app.notion.com/p/41db4bc69659813dacdadbd5170d39ec) · [Approved system design](https://chatgpt.com/library?file_id=libfile_c279a54d91ac81919ff2ae654a07b7d9&account_id=personal) · [VP-15 FHIR delivery](https://app.notion.com/p/41db4bc6965981cb9c24f7ad64bfb7fb) · [VP-23 staging acceptance](https://app.notion.com/p/41db4bc6965981a4a2bdf5fa7d28416e)

## Care team decisions

| Decision to record | Accountable role | Approval and evidence |
| --- | --- | --- |
| For each pilot finding in scope, approve minimum sensitivity, reference standard, evaluation cohort, minimum positive support, and the rule for declaring a target met. Record which model outputs may inform clinician review. | Clinical lead with the care team | Pending. Link the signed target table and validation evidence. |
| Define urgent findings and how the clinician confirms them. For each alert, define the primary responder, backup and after-hours coverage, alert channel, clock start, time to acknowledgment, and time to action. | Clinical lead with the care team | Pending. Link the signed procedure and the alert-to-owner table. |
| Specify escalation if delivery fails, the alert is unacknowledged, or there is no clinician available. Define how the team documents response and closes the alert. | Clinical lead with hospital care operations | Pending. A missed-acknowledgment drill can verify the decision in staging. |

Patients can see the recording and review status at intake. Patient-facing findings come from the signed review. Scores and explanations are limited to authorized clinicians. Hospital delivery contains signed findings and uses a stable report ID across retries. Each signed correction links to its previous signed version.

## Hospital interface decisions

| Decision to record | Accountable role | Approval and evidence |
| --- | --- | --- |
| Confirm FHIR release, capability statement, profile URLs and versions, and required fields for the report, observations, subject, encounter/order, and signer. | Hospital interoperability lead | Pending. Link the capability statement and profile validation output. |
| Confirm report and observation code systems, code values, required units, identifier namespaces, and how the hospital resolves patient and practitioner references. | Hospital interoperability lead | Pending. Link the agreed code and identifier table. |
| Confirm supported delivery method, preconditions and stable-ID lookup, including the response and receipt for success, retry after a lost acknowledgment, rejected payload, and temporary outage. | Hospital interoperability lead | Pending. Link de-identified requests and responses from the hospital test endpoint. |
| Confirm correction and amendment status, order of updates, preservation of the prior version, and the outcome of retrying an older delivery after a correction. | Hospital interoperability lead with the clinical lead | Pending. Link the staged correction and its previous-version reference. |

## Synthetic FHIR R4 example

The example assumes a FHIR R4 endpoint that accepts transaction bundles and allows update-as-create at supplied IDs. All identifiers and codes below are fictional. Assume the endpoint has fixtures for `Patient/example-patient` and `Practitioner/example-clinician`. The hospital interoperability lead will replace these assumptions with the confirmed profile and update method.

```json
{
  "resourceType": "Bundle",
  "type": "transaction",
  "entry": [
    {
      "fullUrl": "https://fhir.example.invalid/Observation/example-ecg-observation",
      "resource": {
        "resourceType": "Observation",
        "id": "example-ecg-observation",
        "status": "final",
        "code": {
          "coding": [{"system": "https://fhir.example.invalid/codes", "code": "example-reviewed-finding"}]
        },
        "subject": {"reference": "Patient/example-patient"},
        "valueString": "Synthetic reviewed finding for interface testing"
      },
      "request": {"method": "PUT", "url": "Observation/example-ecg-observation"}
    },
    {
      "fullUrl": "https://fhir.example.invalid/DiagnosticReport/example-ecg-report",
      "resource": {
        "resourceType": "DiagnosticReport",
        "id": "example-ecg-report",
        "identifier": [
          {"system": "https://fhir.example.invalid/report-identifiers", "value": "example-ecg-report"}
        ],
        "status": "final",
        "code": {
          "coding": [{"system": "https://fhir.example.invalid/codes", "code": "example-ecg-report"}]
        },
        "subject": {"reference": "Patient/example-patient"},
        "resultsInterpreter": [{"reference": "Practitioner/example-clinician"}],
        "result": [{"reference": "Observation/example-ecg-observation"}]
      },
      "request": {"method": "PUT", "url": "DiagnosticReport/example-ecg-report"}
    }
  ]
}
```

Expected first response for the assumed endpoint is HTTP `200 OK` and a transaction-response Bundle with one successful entry per request in the same order. Example history IDs are illustrative.

```json
{
  "resourceType": "Bundle",
  "type": "transaction-response",
  "entry": [
    {"response": {"status": "201 Created", "location": "Observation/example-ecg-observation/_history/1", "etag": "W/\"1\""}},
    {"response": {"status": "201 Created", "location": "DiagnosticReport/example-ecg-report/_history/1", "etag": "W/\"1\""}}
  ]
}
```

| Staging case | Expected outcome |
| --- | --- |
| Initial signed delivery | One logical DiagnosticReport links to the reviewed Observation for the same subject. Save the hospital receipt and version references. |
| Lost acknowledgment and retry of the same signed version | Resolve to the same logical report and Observation. Under the example PUT method, expect successful update entries such as `200 OK`. Confirm whether the hospital creates new technical history versions for replay. |
| Signed correction | Update the same logical report through the approved hospital method. Confirm correction status, the corrected Observation links, preservation of the prior report, and the receipt for the new signed version. |
| Earlier version retried after correction | The hospital retains the corrected current report. Confirm the accepted delivery-order or version precondition and its response. |
| Invalid entry in an atomic transaction | Expect an error with an OperationOutcome. Verify that neither resource is partially committed and capture a safe failure receipt. |

[HL7 FHIR R4 DiagnosticReport](https://hl7.org/fhir/R4/diagnosticreport.html) · [HL7 FHIR R4 REST and transactions](https://hl7.org/fhir/R4/http.html) · [HL7 FHIR R4 report status codes](https://www.hl7.org/fhir/R4/codesystem-diagnostic-report-status.xml.html)

## Sign-off

- [ ] Named clinical lead signs the sensitivity targets, urgent-finding procedure, alert ownership, response times and escalation procedure.
- [ ] Named hospital interoperability lead signs the interface decisions and links the accepted de-identified request, response, replay and amendment evidence.
- [ ] VP-23 staging evidence is linked and required clinical sign-off is recorded before the first pilot use.

Record the approver name, date, version of this record and evidence link for each decision.
