export async function read(path, options) {
  const response = await fetch(path, options)
  if (response.status === 401) throw new Error("Your session has expired. Sign in again.")
  if (response.status === 404) throw new Error("This recording is unavailable.")
  if (response.status === 409) throw new Error("The current review changed. Reload before signing.")
  if (!response.ok) throw new Error("The service could not complete this request.")
  return response.json()
}

export function plotRecording(recording, overlays = null) {
  const target = document.querySelector("#traces")
  const maximum = Math.max(2, ...recording.waveform.map((samples) => Math.max(...samples.map(Math.abs))))
  const scale = Math.ceil(maximum * 10) / 10
  const plots = recording.leads.map((lead, index) => {
    const figure = document.createElement("figure")
    const caption = document.createElement("figcaption")
    caption.textContent = `${lead} · 10 s · ±${scale} mV`
    const canvas = document.createElement("canvas")
    canvas.width = 1200
    canvas.height = 180
    canvas.setAttribute("role", "img")
    canvas.setAttribute("aria-label", `Original ECG lead ${lead}`)
    figure.append(caption, canvas)
    const context = canvas.getContext("2d")
    const samples = recording.waveform[index]
    const overlay = overlays?.length === 1 ? overlays[0] : overlays?.[index]
    const width = canvas.width
    const height = canvas.height
    const positivePeak = overlay ? Math.max(...overlay.map(Math.abs)) : 0
    if (positivePeak) {
      for (const [i, value] of overlay.entries()) {
        context.fillStyle = `rgba(183, 103, 24, ${.55 * Math.abs(value) / positivePeak})`
        context.fillRect(i * width / overlay.length, 0, width / overlay.length + 1, height)
      }
    }
    context.strokeStyle = "#d5e5db"
    context.beginPath()
    for (let i = 1; i < 10; i += 1) {
      context.moveTo(i * width / 10, 0)
      context.lineTo(i * width / 10, height)
    }
    context.moveTo(0, height / 2)
    context.lineTo(width, height / 2)
    context.stroke()
    context.strokeStyle = "#174635"
    context.lineWidth = 2
    context.beginPath()
    for (const [i, sample] of samples.entries()) {
      const x = i * width / (samples.length - 1)
      const y = height * (.5 - sample / (2 * scale))
      if (i === 0) context.moveTo(x, y)
      else context.lineTo(x, y)
    }
    context.stroke()
    return figure
  })
  target.replaceChildren(...plots)
}

export const findingLabels = {
  NORM: "Normal ECG",
  MI: "Myocardial infarction",
  ISCHEMIA: "Ischemia",
  STTC: "ST–T change",
  BBB: "Bundle branch block",
  OTHER_CD: "Other conduction disturbance",
  HYP: "Hypertrophy",
}
