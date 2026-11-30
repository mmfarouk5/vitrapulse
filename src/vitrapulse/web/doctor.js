import {action, node, recordingList} from './common.js';
import {waveformViewer} from './waveform.js';

function post(method, fields) {
  return {method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(fields)};
}

function renderScores(container, scores, explain) {
  const table = node('table');
  table.createCaption().textContent = 'Model scores';
  const header = table.createTHead().insertRow();
  for (const text of ['Target', 'Score', 'Threshold', 'Overlay']) {
    const column = node('th', text);
    column.scope = 'col';
    header.append(column);
  }
  const body = table.createTBody();
  for (const [i, target] of scores.labels.entries()) {
    const row = body.insertRow();
    const name = node('th', target);
    name.scope = 'row';
    row.append(name);
    const cell = row.insertCell();
    cell.textContent = (100 * scores.scores[i]).toFixed(1) + '%';
    if (scores.scores[i] >= scores.thresholds[i]) {
      cell.className = 'flagged';
      cell.append(node('small', 'At or above threshold'));
    }
    row.insertCell().textContent = (100 * scores.thresholds[i]).toFixed(1) + '%';
    const button = action('Explain', () => explain(target, button));
    button.setAttribute('aria-label', 'Explain ' + target);
    row.insertCell().append(button);
  }
  container.replaceChildren(table);
}

export async function render({root, api, id, user, navigate, signal, intent, setLeaveGuard}) {
  root.innerHTML = `
    <div class="doctor-columns">
      <nav class="queue" id="assigned-queue" aria-labelledby="queue-title" tabindex="-1">
        <div class="section-title"><h1 id="queue-title">Assigned recordings</h1><span id="queue-total" class="queue-count"></span></div>
        <div class="queue-filters">
          <label class="filter"><input type="checkbox" id="waiting"> Waiting for doctor (<span id="count">0</span>)</label>
          <label class="filter"><input type="checkbox" id="hide-signed"> Hide signed reports</label>
          <button type="button" class="quiet" id="reload">Refresh</button>
        </div>
        <div id="cases" class="queue-items"></div>
      </nav>
      <section id="case" aria-label="Recording review" tabindex="-1"></section>
    </div>`;
  let queue = [];
  let visible = [];
  const filter = root.querySelector('#waiting');
  const hideSigned = root.querySelector('#hide-signed');
  const hideSignedKey = 'vitrapulse.hideSigned.' + user.id;
  filter.checked = sessionStorage.getItem('vitrapulse.waiting') === 'true';
  hideSigned.checked = sessionStorage.getItem(hideSignedKey) === 'true';
  function drawQueue() {
    const waiting = queue.filter(record => record.status === 'Waiting for doctor');
    root.querySelector('#count').textContent = waiting.length;
    const cases = root.querySelector('#cases');
    visible = filter.checked ? waiting :
      hideSigned.checked ? queue.filter(record => record.status !== 'Report ready') : queue;
    const total = root.querySelector('#queue-total');
    total.textContent = visible.length;
    total.setAttribute('aria-label', visible.length + ' recordings shown');
    recordingList(cases, visible, id, recording => navigate(recording, 'case'));
    if (filter.checked && !visible.length) cases.textContent = 'No recordings waiting for a doctor.';
    else if (hideSigned.checked && !visible.length && queue.length) cases.textContent = 'No unsigned recordings.';
  }
  filter.onchange = () => {
    sessionStorage.setItem('vitrapulse.waiting', filter.checked);
    drawQueue();
  };
  hideSigned.onchange = () => {
    sessionStorage.setItem(hideSignedKey, hideSigned.checked);
    drawQueue();
  };
  async function loadQueue() {
    const records = await api('/recordings');
    if (!signal.aborted) { queue = records; drawQueue(); }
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
    if (intent === 'case' && visible.length) return navigate(visible[0].id, 'case');
    panel.innerHTML = `<header class="case-heading">
      <h2>Recording review</h2>
      <p class="muted">Select an assigned recording to review.</p>
    </header>`;
    return;
  }
  const path = '/recordings/' + encodeURIComponent(id);
  const record = await api(path);
  if (signal.aborted) return;
  panel.innerHTML = `
    <header class="case-heading">
      <h2 id="case-id"></h2>
      <div class="actions"><span class="status" id="case-status"></span></div>
    </header>
    <nav class="jump" aria-label="Review sections">
      <button type="button" data-section="wave">Waveform</button><button type="button" data-section="model">Model review</button><button type="button" data-section="report">Report</button>
      <button type="button" id="stack-findings" aria-pressed="false">Stack findings</button>
    </nav>
    <div class="review-panels">
      <section class="panel wave-panel" id="wave-section" tabindex="-1">
        <div class="wave-heading">
          <h2>Original waveform</h2>
          <p id="quality" class="quality"></p>
          <div id="overlay-status" aria-live="polite"></div>
        </div>
        <div id="viewer"></div>
      </section>
      <div class="panel review-panel">
        <section id="report-section" tabindex="-1">
          <h2>Report</h2>
          <label for="findings">Findings</label>
          <textarea rows="5" id="findings"></textarea><span id="save-state" role="status"></span>
          <div class="actions">
            <button id="release" type="button" class="primary">Sign and release</button>
            <button id="draft" type="button" class="quiet">Save draft</button>
            <button id="repeat" type="button" class="quiet">Request repeat ECG</button>
          </div>
          <p id="review-message" role="status"></p>
        </section>
        <section id="model-section" tabindex="-1">
          <div class="section-title"><h2>Model review</h2><button id="scores" type="button" class="quiet" aria-expanded="false" aria-controls="score-data">Show scores</button></div>
          <div id="score-data"></div>
          <p id="model-message" role="status"></p>
        </section>
      </div>
    </div>`;
  for (const button of panel.querySelectorAll('[data-section]')) {
    button.onclick = () => {
      const section = panel.querySelector('#' + button.dataset.section + '-section');
      section.focus({preventScroll: true});
      section.scrollIntoView({block: 'start'});
    };
  }
  const stack = panel.querySelector('#stack-findings');
  stack.onclick = () => stack.setAttribute('aria-pressed', panel.classList.toggle('stacked'));
  const status = panel.querySelector('#case-status');
  function setStatus(value) {
    status.textContent = value;
    status.dataset.state = value;
  }
  setStatus(record.status);
  const caseId = panel.querySelector('#case-id');
  const copy = action('Copy ID', async () => {
    try {
      await navigator.clipboard.writeText(id);
      copy.textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(caseId.firstChild);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
    }
  });
  caseId.append(node('span', 'ECG ' + id));
  status.after(copy);
  const flags = record.quality || [];
  panel.querySelector('#quality').textContent = flags.map(flag =>
    flag.reason.replaceAll('_', ' ') + (flag.leads.length ? ' · ' + flag.leads.join(', ') : '')
  ).join(' / ');
  const findings = panel.querySelector('#findings');
  findings.value = record.findings || '';
  let saved = findings.value;
  const state = panel.querySelector('#save-state');
  findings.oninput = () => { state.textContent = findings.value === saved ? '' : 'Unsaved changes'; };
  window.addEventListener('beforeunload', event => {
    if (findings.value !== saved) event.preventDefault();
  }, {signal});
  let deciding = false;
  setLeaveGuard(async () => {
    if (deciding || draft.disabled) return false;
    if (findings.value === saved) return true;
    deciding = true;
    const dialog = node('dialog');
    dialog.setAttribute('aria-label', 'Unsaved findings');
    dialog.append(node('h2', 'Unsaved findings'));
    if (!version) dialog.append(action('Save draft and continue', () => dialog.close('save')));
    dialog.append(action('Discard changes', () => dialog.close('discard')), action('Stay', () => dialog.close('stay')));
    panel.append(dialog);
    const answer = new Promise(resolve => { dialog.onclose = () => resolve(dialog.returnValue); });
    dialog.showModal();
    dialog.lastElementChild.focus();
    const choice = await answer;
    dialog.remove();
    const leave = choice === 'discard' || (choice === 'save' && await change('draft'));
    deciding = false;
    return leave;
  });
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
    findings.readOnly = true;
    for (const button of [draft, release, repeat]) button.disabled = true;
    try {
      const options = kind === 'repeat' ? {method: 'POST'} :
        kind === 'draft' ? post('PUT', {findings: text}) :
        post('POST', {findings: text, expected_version: version});
      const result = await api(path + '/' + kind, options);
      if (signal.aborted) return;
      if (kind === 'release') {
        version = result.version;
        setStatus('Report ready');
        reviewMsg.textContent = 'Signed report released · version ' + version;
      } else if (kind === 'repeat') {
        setStatus('Repeat ECG requested');
        reviewMsg.textContent = 'Repeat ECG requested.';
      } else reviewMsg.textContent = 'Draft saved.';
      if (kind !== 'repeat') {
        saved = findings.value;
        state.textContent = (kind === 'draft' ? 'Draft saved at ' : 'Signed at ') + new Date().toLocaleTimeString();
      }
      updateActions();
      await loadQueue();
      return true;
    } catch (error) {
      if (!signal.aborted) reviewMsg.textContent = error.message;
    } finally {
      findings.readOnly = false;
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
    const requestId = ++scoreRequest;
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
      overlayStatus.scrollIntoView({block: 'center'});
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
      toggle.setAttribute('aria-expanded', 'false');
      return;
    }
    toggle.disabled = true;
    try {
      const scores = await api(path + '/scores');
      if (signal.aborted) return;
      renderScores(scoreData, scores, explain);
      toggle.textContent = 'Hide scores';
      toggle.setAttribute('aria-expanded', 'true');
    } catch (error) {
      if (!signal.aborted) modelMsg.textContent = 'Scores unavailable. You can continue the review.';
    } finally {
      toggle.disabled = false;
    }
  };
}
