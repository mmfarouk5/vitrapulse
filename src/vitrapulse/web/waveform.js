import {node} from './common.js';

function mvFactor(unit) {
  return {V: 1000, mV: 1, uV: .001, 'µV': .001, 'μV': .001}[unit];
}

export function waveformViewer(container, leads, signal) {
  container.innerHTML = `
    <div class="wave-controls">
      <label>Time window <select id="window"></select></label>
      <label>Voltage per division <select id="voltage">
        <option value=".25">0.25 mV</option><option value=".5">0.5 mV</option>
        <option value="1">1 mV</option><option value="2">2 mV</option>
        <option value="5">5 mV</option><option value="10">10 mV</option>
      </select></label>
      <label>Start time <input id="pan" type="range" min="0" value="0" step=".01"></label>
    </div>
    <p class="scale" id="axes"></p>
    <div class="waves" aria-label="Original waveform leads"></div>`;
  const span = container.querySelector('#window');
  const gain = container.querySelector('#voltage');
  const pan = container.querySelector('#pan');
  const duration = Math.max(...leads.map(lead => lead.samples.length / lead.rate_hz));
  const windows = [...new Set([duration, 5, 2, 1].filter(size => size > 0 && size <= duration))];
  windows.forEach(size => span.add(new Option(size.toFixed(2) + ' s', size)));
  let peak = 0;
  for (const lead of leads) {
    const factor = mvFactor(lead.unit);
    if (factor === undefined) continue;
    for (const value of lead.samples) {
      if (Number.isFinite(value)) peak = Math.max(peak, Math.abs(value * factor));
    }
  }
  const initialGain = [.25, .5, 1, 2, 5, 10].find(step => step * 2 >= peak) || 10;
  gain.value = String(initialGain).replace(/^0\./, '.');
  const charts = leads.map(lead => {
    const figure = node('figure');
    const cap = node('figcaption');
    const unit = lead.unit || 'unknown units';
    const skew = lead.skew_samples ? ' · skew ' + lead.skew_samples + ' samples' : '';
    const label = node('strong', lead.name);
    const metadata = node('span', lead.rate_hz + ' Hz · ' + unit + skew);
    const canvas = node('canvas');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'Original lead ' + lead.name + ', ' + lead.rate_hz + ' Hz, ' + unit);
    const expand = node('button', 'Expand');
    expand.type = 'button';
    expand.className = 'expand';
    expand.setAttribute('aria-label', 'Expand lead ' + lead.name);
    let previousScroll;
    expand.onclick = () => {
      if (!figure.classList.contains('focused')) previousScroll = window.scrollY;
      const focused = figure.classList.toggle('focused');
      figure.parentElement.classList.toggle('focus-mode', focused);
      expand.textContent = focused ? 'All leads' : 'Expand';
      expand.setAttribute('aria-label', focused ? 'Return to all leads' : 'Expand lead ' + lead.name);
      draw();
      if (focused) container.scrollIntoView({block: 'start'});
      else window.scrollTo(0, previousScroll);
    };
    cap.append(label, expand, metadata);
    figure.append(cap, canvas);
    container.querySelector('.waves').append(figure);
    return canvas;
  });
  let attribution = null;
  let attributionMax = 0;

  function draw() {
    const palette = getComputedStyle(document.documentElement);
    const color = name => palette.getPropertyValue(name).trim();
    const windowSize = Number(span.value);
    pan.max = Math.max(0, duration - windowSize);
    pan.disabled = Number(pan.max) === 0;
    const start = Number(pan.value);
    const timeDivision = windowSize / 5;
    container.querySelector('#axes').textContent =
      start.toFixed(2) + '–' + (start + windowSize).toFixed(2) + ' s · ' +
      timeDivision.toFixed(2) + ' s/div · ' + Number(gain.value) + ' mV/div for calibrated leads';
    charts.forEach((canvas, channel) => {
      const lead = leads[channel];
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (!width || !height) return;
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      const ctx = canvas.getContext('2d');
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      const factor = mvFactor(lead.unit);
      const calibrated = factor !== undefined;
      // An uncalibrated channel stays in its declared native units.
      let scale = Number(gain.value);
      if (!calibrated) {
        let largest = 0;
        for (const value of lead.samples) {
          if (Number.isFinite(value)) largest = Math.max(largest, Math.abs(value));
        }
        scale = largest / 2 || 1;
        canvas.previousElementSibling.lastElementChild.textContent =
          lead.rate_hz + ' Hz · ' + scale.toPrecision(3) + ' ' + (lead.unit || 'units') + '/div';
      }
      const yOf = value => height / 2 - (value * (factor ?? 1) / scale) * height / 4;
      const xOf = index => (index / lead.rate_hz - start) * width / windowSize;
      ctx.fillStyle = color('--wave-paper');
      ctx.fillRect(0, 0, width, height);
      ctx.strokeStyle = color('--wave-grid-minor');
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 1; i < 25; ++i) {
        ctx.moveTo(i * width / 25, 0);
        ctx.lineTo(i * width / 25, height);
      }
      for (let i = 1; i < 20; ++i) {
        ctx.moveTo(0, i * height / 20);
        ctx.lineTo(width, i * height / 20);
      }
      ctx.stroke();
      ctx.strokeStyle = color('--wave-grid');
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 1; i < 5; ++i) {
        ctx.moveTo(i * width / 5, 0);
        ctx.lineTo(i * width / 5, height);
      }
      for (let i = 1; i < 4; ++i) {
        ctx.moveTo(0, i * height / 4);
        ctx.lineTo(width, i * height / 4);
      }
      ctx.stroke();
      const first = Math.max(0, Math.floor(start * lead.rate_hz));
      const last = Math.min(lead.samples.length - 1, Math.ceil((start + windowSize) * lead.rate_hz));
      if (attribution && attributionMax) {
        const weights = attribution[channel].values;
        // Choose the largest absolute attribution in each screen column at its native time.
        const columns = new Float32Array(Math.ceil(width));
        for (let i = first; i <= last; ++i) {
          const column = Math.min(columns.length - 1, Math.max(0, Math.floor(xOf(i))));
          if (Math.abs(weights[i]) > Math.abs(columns[column])) columns[column] = weights[i];
        }
        for (let x = 0; x < columns.length; ++x) {
          const weight = columns[x];
          if (!weight) continue;
          ctx.globalAlpha = .65 * Math.abs(weight) / attributionMax;
          ctx.fillStyle = color(weight > 0 ? '--wave-positive' : '--wave-negative');
          ctx.fillRect(x, 0, 1, height);
        }
        ctx.globalAlpha = 1;
      }
      ctx.strokeStyle = color('--wave-line');
      ctx.lineWidth = 1.35;
      ctx.beginPath();
      let penDown = false;
      for (let index = first; index <= last; ++index) {
        const sample = lead.samples[index];
        if (!Number.isFinite(sample)) {
          penDown = false;
          continue;
        }
        const x = xOf(index);
        const y = yOf(sample);
        if (penDown) ctx.lineTo(x, y);
        else ctx.moveTo(x, y);
        penDown = true;
      }
      ctx.stroke();
    });
  }
  function setOverlay(overlay) {
    if (overlay && (overlay.length !== leads.length || leads.some((lead, index) => {
      const aligned = overlay[index];
      return aligned.name !== lead.name || aligned.rate_hz !== lead.rate_hz ||
        aligned.values.length !== lead.samples.length;
    }))) throw new Error('This explanation could not be aligned with the original.');
    attribution = overlay;
    attributionMax = 0;
    for (const lead of overlay || []) {
      for (const value of lead.values) attributionMax = Math.max(attributionMax, Math.abs(value));
    }
    draw();
  }
  span.onchange = draw;
  gain.onchange = draw;
  pan.oninput = draw;
  const observer = new ResizeObserver(draw);
  observer.observe(container);
  window.addEventListener('vitrapulse:themechange', draw, {signal});
  signal.addEventListener('abort', () => observer.disconnect(), {once: true});
  draw();
  return setOverlay;
}
