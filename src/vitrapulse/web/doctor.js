import {action, node, recordingList} from './common.js';
import {waveformViewer} from './waveform.js';

function post(method, fields) {
  return {method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(fields)};
}

function renderScores(container, scores, explain) {
  const table = node('table');
  table.createCaption().textContent = 'Model scores';
  const header = table.createTHead().insertRow();
  for (const text of ['Target', 'Score', 'Threshold']) header.append(node('th', text));
  const body = table.createTBody();
  for (const [i, target] of scores.labels.entries()) {
    const row = body.insertRow();
    const name = node('th', target);
    name.scope = 'row';
    row.append(name);
    const cell = row.insertCell();
    cell.textContent = (100 * scores.scores[i]).toFixed(1) + '%';
    if (scores.scores[i] >= scores.thresholds[i]) cell.className = 'flagged';
    row.insertCell().textContent = (100 * scores.thresholds[i]).toFixed(1) + '%';
  }
  const controls = node('div', undefined, 'actions');
  const label = node('label', 'Target to explain');
  const select = node('select');
  for (const target of scores.labels) select.add(new Option(target, target));
  label.append(select);
  const explainButton = action('Explain this score', () => explain(select.value, explainButton));
  controls.append(label, explainButton);
  container.replaceChildren(table, controls);
}

export async function render({root, api, id, navigate, signal}) {
  root.innerHTML = `
    <h1>Assigned recordings</h1>
    <div class="doctor-columns">
      <nav class="panel queue" aria-label="Assigned case queue">
        <div class="section-title"><h2>Queue</h2><button type="button" class="quiet" id="reload">Refresh</button></div>
        <div id="cases"></div>
      </nav>
      <div id="case" aria-label="Recording review"></div>
    </div>`;
  async function loadQueue() {
    const records = await api('/recordings');
    if (!signal.aborted) recordingList(root.querySelector('#cases'), records, id, navigate);
  }
  root.querySelector('#reload').onclick = async () => {
    try { await loadQueue(); }
    catch (error) {
      if (!signal.aborted) root.querySelector('#cases').textContent = error.message;
    }
  };
  await loadQueue();
  if (signal.aborted) return;
  const panel = root.querySelector('#case');
  if (!id) {
    panel.append(node('p', 'Select an assigned recording to review.', 'empty'));
    return;
  }
  const path = '/recordings/' + encodeURIComponent(id);
  const record = await api(path);
  if (signal.aborted) return;
  panel.innerHTML = `
    <section class="panel">
      <div class="section-title"><h2>Original waveform</h2><span class="status" id="case-status"></span></div>
      <p class="identifier muted" id="case-id"></p>
      <p id="quality" class="quality"></p>
      <div id="viewer"></div>
    </section>
    <section class="panel">
      <div class="section-title"><h2>Model review</h2><button id="scores" type="button" class="quiet">Show scores</button></div>
      <div id="score-data"></div><div id="overlay-status" aria-live="polite"></div>
      <p id="model-message" role="status"></p>
    </section>
    <section class="panel">
      <h2>Report</h2>
      <label for="findings">Findings</label>
      <textarea rows="5" id="findings"></textarea>
      <div class="actions">
        <button id="release" type="button" class="primary">Sign and release</button>
        <button id="draft" type="button" class="quiet">Save draft</button>
        <button id="repeat" type="button" class="quiet">Request repeat ECG</button>
      </div>
      <p id="review-message" role="status"></p>
    </section>`;
  panel.querySelector('#case-status').textContent = record.status;
  panel.querySelector('#case-id').textContent = 'ECG ' + id;
  const flags = record.quality || [];
  panel.querySelector('#quality').textContent = flags.map(flag =>
    flag.reason.replaceAll('_', ' ') + (flag.leads.length ? ' · ' + flag.leads.join(', ') : '')
  ).join(' / ');
  const findings = panel.querySelector('#findings');
  findings.value = record.findings || '';
  const reviewMsg = panel.querySelector('#review-message');
  const draft = panel.querySelector('#draft');
  const repeat = panel.querySelector('#repeat');
  const release = panel.querySelector('#release');
  let version = record.version || 0;
  const updateActions = () => {
    release.textContent = version ? 'Sign amendment' : 'Sign and release';
    draft.hidden = repeat.hidden = version > 0;
  };
  updateActions();
  async function change(kind) {
    const text = findings.value.trim();
    if (kind !== 'repeat' && !text) {
      reviewMsg.textContent = 'Enter findings before saving or signing.';
      findings.focus();
      return;
    }
    for (const button of [draft, release, repeat]) button.disabled = true;
    try {
      const options = kind === 'repeat' ? {method: 'POST'} :
        kind === 'draft' ? post('PUT', {findings: text}) :
        post('POST', {findings: text, expected_version: version});
      const result = await api(path + '/' + kind, options);
      if (signal.aborted) return;
      if (kind === 'release') {
        version = result.version;
        panel.querySelector('#case-status').textContent = 'Report ready';
        reviewMsg.textContent = 'Signed report released · version ' + version;
      } else if (kind === 'repeat') {
        panel.querySelector('#case-status').textContent = 'Repeat ECG requested';
        reviewMsg.textContent = 'Repeat ECG requested.';
      } else reviewMsg.textContent = 'Draft saved.';
      updateActions();
      await loadQueue();
    } catch (error) {
      if (!signal.aborted) reviewMsg.textContent = error.message;
    } finally {
      for (const button of [draft, release, repeat]) button.disabled = false;
    }
  }
  draft.onclick = () => change('draft');
  repeat.onclick = () => change('repeat');
  release.onclick = () => change('release');
  const viewer = panel.querySelector('#viewer');
  let setOverlay;
  try {
    const {leads} = await api(path + '/original');
    if (signal.aborted) return;
    if (leads.length) setOverlay = waveformViewer(viewer, leads, signal);
    else viewer.textContent = 'The original waveform is unavailable.';
  } catch (error) {
    if (signal.aborted) return;
    viewer.textContent = 'The original waveform could not be displayed.';
  }
  const toggle = panel.querySelector('#scores');
  const scoreData = panel.querySelector('#score-data');
  const modelMsg = panel.querySelector('#model-message');
  const overlayStatus = panel.querySelector('#overlay-status');
  let scoreRequest = 0;
  function hideOverlay() {
    setOverlay?.(null);
    overlayStatus.replaceChildren();
  }
  async function explain(target, button) {
    const requestId = scoreRequest;
    button.disabled = true;
    modelMsg.textContent = '';
    try {
      if (!setOverlay) throw new Error('The original waveform must be available to show an explanation.');
      const result = await api(path + '/explanations', post('POST', {target}));
      if (signal.aborted || requestId !== scoreRequest) return;
      setOverlay(result.overlay);
      overlayStatus.replaceChildren(
        node('p', target + ' attribution · orange increases the logit, blue decreases it.'),
        action('Hide overlay', hideOverlay),
      );
    } catch (error) {
      if (!signal.aborted && requestId === scoreRequest) modelMsg.textContent = 'Explanation unavailable. You can continue the review.';
    } finally {
      button.disabled = false;
    }
  }
  toggle.onclick = async () => {
    scoreRequest++;
    modelMsg.textContent = '';
    if (scoreData.childElementCount) {
      hideOverlay();
      scoreData.replaceChildren();
      toggle.textContent = 'Show scores';
      return;
    }
    toggle.disabled = true;
    try {
      const scores = await api(path + '/scores');
      if (signal.aborted) return;
      renderScores(scoreData, scores, explain);
      toggle.textContent = 'Hide scores';
    } catch (error) {
      if (!signal.aborted) modelMsg.textContent = 'Scores unavailable. You can continue the review.';
    } finally {
      toggle.disabled = false;
    }
  };
}
