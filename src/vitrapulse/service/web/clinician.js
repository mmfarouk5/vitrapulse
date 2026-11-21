import { findingLabels, plotRecording, read } from "./waveform.js"

const status = document.querySelector("#status")
const form = document.querySelector("#review")

async function start() {
  const id = window.location.pathname.split("/").at(-1)
  if (id === "review") {
    const records = await read("/reviews")
    status.textContent = records.length ? "Awaiting review" : "No ECGs are awaiting review."
    document.querySelector("#queue").replaceChildren(...records.map((record) => {
      const row = document.createElement("li")
      const link = document.createElement("a")
      link.href = `/clinician/review/${encodeURIComponent(record.id)}`
      link.textContent = new Date(record.captured_at).toLocaleString()
      row.append(link)
      return row
    }))
    return
  }
  const recordPath = `/recordings/${encodeURIComponent(id)}`
  const reviewPath = `/reviews/${encodeURIComponent(id)}`
  const [record, result, prior] = await Promise.all([
    read(recordPath), read(reviewPath), read(`${recordPath}/report`),
  ])
  plotRecording(record)
  const quality = document.querySelector("#quality")
  const list = Object.entries(result.quality).map(([flag, leads]) => {
    const item = document.createElement("li")
    item.textContent = `${flag.replaceAll("_", " ")} · ${leads.join(", ")}`
    return item
  })
  if (list.length === 0) {
    const item = document.createElement("li")
    item.textContent = "No quality flags recorded."
    list.push(item)
  }
  quality.querySelector("ul").replaceChildren(...list)
  quality.hidden = false
  const controls = []
  for (const [index, label] of result.class_order.entries()) {
    const row = document.createElement("tr")
    for (const value of [findingLabels[label], result.scores[index].toFixed(3), result.thresholds[index].toFixed(3), result.flags[index] ? "Yes" : "No"]) {
      row.insertCell().textContent = value
    }
    const decision = document.createElement("select")
    decision.setAttribute("aria-label", `Decision for ${findingLabels[label]}`)
    decision.required = true
    for (const [value, text] of [["", "Choose"], ["present", "Present"], ["absent", "Absent"], ["indeterminate", "Indeterminate"]]) {
      decision.append(new Option(text, value))
    }
    const uncertainty = document.createElement("input")
    uncertainty.type = "checkbox"
    uncertainty.setAttribute("aria-label", `Uncertainty for ${findingLabels[label]}`)
    if (prior) {
      decision.value = prior.findings[index].decision
      uncertainty.checked = prior.findings[index].uncertainty
    }
    row.insertCell().append(decision)
    row.insertCell().append(uncertainty)
    form.querySelector("tbody").append(row)
    controls.push([label, decision, uncertainty])
    document.querySelector("#overlay-target").append(new Option(findingLabels[label], label))
  }
  form.hidden = false
  document.querySelector("#explanations").hidden = !result.explanations_available
  const overlayStatus = document.querySelector("#overlay-status")
  document.querySelector("#overlay").onclick = async () => {
    const target = document.querySelector("#overlay-target").value
    const method = document.querySelector("#overlay-method").value
    overlayStatus.textContent = "Calculating model explanation…"
    try {
      const overlay = await read(`${reviewPath}/explanation?target=${encodeURIComponent(target)}&method=${encodeURIComponent(method)}`)
      plotRecording(record, overlay.overlay)
      overlayStatus.textContent = overlay.method === "grad-cam" ? "Grad-CAM highlights time regions across leads." : "Integrated Gradients highlights signal attribution by lead and time."
    } catch (error) {
      overlayStatus.textContent = error.message
    }
  }
  document.querySelector("#clear-overlay").onclick = () => {
    plotRecording(record)
    overlayStatus.textContent = ""
  }
  const sign = document.querySelector("#sign")
  sign.textContent = prior ? "Sign correction" : "Sign report"
  status.textContent = prior ? `Signed version ${prior.version}` : `Model package ${result.package_version}`
  form.addEventListener("submit", async (event) => {
    event.preventDefault()
    sign.disabled = true
    try {
      const report = await read(`${reviewPath}/sign`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prior_id: prior?.id ?? null,
          findings: controls.map(([label, decision, uncertainty]) => ({ label, decision: decision.value, uncertainty: uncertainty.checked })),
        }),
      })
      form.hidden = true
      status.textContent = `Signed version ${report.version}. Reload to create a correction.`
    } catch (error) {
      status.textContent = error.message
      sign.disabled = false
    }
  })
}
start().catch((error) => { status.textContent = error.message })
