import { findingLabels, plotRecording, read } from "./waveform.js"

const status = document.querySelector("#status")
const recordingId = window.location.pathname.split("/").at(-1)
const descriptions = {
  queued: "Your ECG is being processed.",
  complete: "Your ECG is ready for clinician review.",
  repeat_requested: "Please repeat the recording. The signal could not be reviewed.",
  failed: "Your ECG could not be processed. Contact your care team.",
}

async function start() {
  const path = `/recordings/${encodeURIComponent(recordingId)}`
  const recording = await read(path)
  document.querySelector("#capture").textContent = new Date(recording.captured_at).toLocaleString()
  plotRecording(recording)
  const stream = new EventSource(`/jobs/${encodeURIComponent(recording.job_id)}/events`)
  let shown = null
  stream.addEventListener("status", async (event) => {
    const state = JSON.parse(event.data).state
    try {
      const report = await read(`${path}/report`)
      status.textContent = report ? "Your signed report is available." : descriptions[state]
      if (!report || shown === report.id) return
      shown = report.id
      document.querySelector("#signed").textContent = `Version ${report.version} · ${new Date(report.signed_at).toLocaleString()}`
      const entries = report.findings.flatMap(({ label, decision, uncertainty }) => {
        const name = document.createElement("dt")
        const value = document.createElement("dd")
        name.textContent = findingLabels[label]
        value.textContent = uncertainty ? `${decision} · Reviewer noted uncertainty` : decision
        return [name, value]
      })
      document.querySelector("#findings").replaceChildren(...entries)
      document.querySelector("#report").hidden = false
    } catch (error) {
      status.textContent = error.message
    }
  })
  stream.onerror = () => {
    if (stream.readyState === EventSource.CLOSED) status.textContent = "Recording status is unavailable."
  }
}
start().catch((error) => { status.textContent = error.message })
