import {action, node, recordingList, reportView} from './common.js';

export async function render({root, api, id, navigate, signal, intent}) {
  root.innerHTML = `
    <header class="workspace-hero">
      <h1>My recordings</h1>
      <p>Upload an ECG, follow its review and read your signed report.</p>
    </header>
    <div class="patient-columns">
      <section class="panel upload-panel">
        <h2>Upload an ECG</h2>
        <p class="muted" id="requirements">Choose the WFDB header (.hea) and signal (.dat) from the same recording. Each file can be up to 8 MiB.</p>
        <form id="upload">
          <label for="pair">Recording files</label>
          <input class="file-picker" type="file" multiple accept=".hea,.dat" id="pair" aria-describedby="requirements pair-error">
          <label for="reviewer">Reviewing doctor</label>
          <select id="reviewer" aria-describedby="reviewer-status" disabled>
            <option value="">Loading doctors…</option>
          </select>
          <p id="reviewer-status" class="field-hint" role="status"></p>
          <button class="primary" type="submit" disabled>Upload recording</button>
          <p id="pair-error" class="notice" role="alert"></p>
        </form>
      </section>
      <section class="panel">
        <div class="section-title"><h2>Recording status</h2><button type="button" id="refresh" class="quiet">Refresh</button></div>
        <div id="detail" aria-live="polite"></div>
        <div id="records"></div>
      </section>
    </div>`;
  const records = root.querySelector('#records');
  const detail = root.querySelector('#detail');
  const alert = root.querySelector('[role=alert]');
  if (id) root.querySelector('.patient-columns').classList.add('selected');
  const pair = root.querySelector('#pair');
  const form = root.querySelector('#upload');
  const reviewer = root.querySelector('#reviewer');
  const reviewerStatus = root.querySelector('#reviewer-status');
  const button = form.querySelector('button');
  let uploadKey;
  async function loadDoctors() {
    button.disabled = true;
    reviewer.disabled = true;
    try {
      const {doctors, assigned_doctor_id} = await api('/doctors');
      if (signal.aborted) return;
      const current = reviewer.value;
      const assigned = doctors.find(doctor => doctor.id === assigned_doctor_id);
      reviewer.replaceChildren(new Option(
        assigned ? 'Assigned doctor (' + assigned.label + ')' :
          doctors.length ? 'No doctor selected' : 'No doctors available',
        '',
      ));
      for (const doctor of doctors) reviewer.add(new Option(doctor.label, doctor.id));
      if (doctors.some(doctor => doctor.id === current)) reviewer.value = current;
      if (reviewer.value !== current) uploadKey = undefined;
      reviewerStatus.textContent = '';
    } catch {
      if (signal.aborted) return;
      if (!reviewer.value) reviewer.options[0].text = 'Use existing assignment';
      reviewerStatus.textContent = 'Could not load doctors. Select Refresh to try again.';
    } finally {
      if (!signal.aborted) {
        reviewer.disabled = reviewer.options.length < 2;
        button.disabled = false;
      }
    }
  }
  function chooseFiles() {
    pair.focus();
    pair.scrollIntoView({block: 'center'});
  }
  function rowAction(record) {
    if (record.status === 'Report ready') return action('View signed report', () => navigate(record.id, 'report'));
    const buttons = document.createDocumentFragment();
    if (record.status === 'Repeat ECG requested') buttons.append(action('Upload repeat ECG', chooseFiles));
    const remove = action('Delete upload', async () => {
      if (!window.confirm('Delete ECG ' + record.id + '? This removes it from doctor review and cannot be undone.')) return;
      remove.disabled = true;
      try {
        await api('/recordings/' + encodeURIComponent(record.id), {method: 'DELETE'});
        if (!signal.aborted) await navigate(record.id === id ? undefined : id);
      } catch (error) {
        if (!signal.aborted) {
          detail.replaceChildren(node('p', error.message, 'notice'));
          displayedStatus = undefined;
          remove.disabled = false;
        }
      }
    });
    buttons.append(remove);
    return buttons;
  }
  let listKey;
  let displayedStatus;
  let refreshing = false;
  const path = '/recordings/' + encodeURIComponent(id);
  async function refresh() {
    if (refreshing) return;
    refreshing = true;
    try {
      const list = await api('/recordings');
      if (signal.aborted) return;
      const key = JSON.stringify(list);
      if (key !== listKey) recordingList(records, list, id, navigate, rowAction);
      listKey = key;
      if (!id) return;
      const item = await api(path);
      if (signal.aborted || item.status === displayedStatus) return;
      displayedStatus = item.status;
      const info = [node('h3', item.status)];
      if (item.reviewer) info.push(node('p', 'Reviewing doctor: ' + item.reviewer.label, 'muted'));
      detail.replaceChildren(...info);
      if (item.status === 'Report ready') {
        const open = action('Open signed report', async () => {
          open.disabled = true;
          try {
            const report = await api(path + '/report');
            if (!signal.aborted) detail.replaceChildren(...info, reportView(report));
          } catch (error) {
            if (!signal.aborted) {
              detail.append(node('p', error.message, 'notice'));
              open.disabled = false;
            }
          }
        });
        detail.append(open);
        if (intent === 'report') { intent = undefined; open.click(); }
      } else if (item.status === 'Repeat ECG requested') {
        detail.append(node('p', 'Your doctor requested a new ECG. Upload a new recording when it is available.'), action('Upload repeat ECG', chooseFiles));
      }
    } catch (error) {
      if (!signal.aborted) {
        displayedStatus = undefined;
        detail.replaceChildren(node('p', error.message, 'notice'));
      }
    } finally {
      refreshing = false;
    }
  }
  root.querySelector('#refresh').onclick = () => {
    if (!button.disabled) void loadDoctors();
    return refresh();
  };
  reviewer.onchange = () => { uploadKey = undefined; };
  pair.onchange = () => { uploadKey = undefined; validate(); };
  function validate() {
    alert.textContent = '';
    const files = Array.from(pair.files);
    const header = files.find(file => file.name.endsWith('.hea'));
    const data = files.find(file => file.name.endsWith('.dat'));
    if (files.length !== 2 || !header || !data) {
      alert.textContent = files.length === 1 && (header || data)
        ? 'Choose both files together: ' + files[0].name + ' and ' + files[0].name.slice(0, -4) + (header ? '.dat.' : '.hea.')
        : 'Choose both the .hea header and the .dat signal file.';
      return;
    }
    if (header.name.slice(0, -4) !== data.name.slice(0, -4)) {
      alert.textContent = 'Choose a header and signal file with the same recording name.';
      return;
    }
    if (files.some(file => file.size === 0 || file.size > 8 * 1024 * 1024)) {
      alert.textContent = 'Choose two nonempty files, each no larger than 8 MiB.';
      return;
    }
    if (files.some(file => !/^[A-Za-z0-9_-]{1,100}\.(hea|dat)$/.test(file.name))) {
      alert.textContent = 'Use a recording name of up to 100 letters, numbers, underscores or hyphens.';
      return;
    }
    return files;
  }
  form.onsubmit = async (event) => {
    event.preventDefault();
    if (button.disabled) return;
    const files = validate();
    if (!files) return;
    const reviewerWasDisabled = reviewer.disabled;
    button.disabled = true;
    button.textContent = 'Uploading…';
    pair.disabled = true;
    reviewer.disabled = true;
    const body = new FormData();
    body.append('format', 'wfdb');
    if (reviewer.value) body.append('doctor_id', reviewer.value);
    for (const file of files) body.append('files', file);
    try {
      uploadKey ??= crypto.randomUUID();
      const item = await api('/recordings', {method: 'POST', headers: {'Idempotency-Key': uploadKey}, body});
      if (!signal.aborted) await navigate(item.id);
    } catch (error) {
      if (!signal.aborted) {
        alert.textContent = error.message;
        button.disabled = false;
        button.textContent = 'Upload recording';
        pair.disabled = false;
        reviewer.disabled = reviewerWasDisabled;
      }
    }
  };
  await Promise.all([refresh(), loadDoctors()]);
  if (signal.aborted) return;
  const timer = window.setInterval(refresh, 5000);
  signal.addEventListener('abort', () => clearInterval(timer), {once: true});
}
