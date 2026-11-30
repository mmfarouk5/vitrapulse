import {action, node, recordingList, reportView} from './common.js';

export async function render({root, api, id, navigate, signal, intent}) {
  root.innerHTML = `
    <header class="workspace-hero">
      <h1>My recordings</h1>
      <p>Send a recording to your doctor and follow its progress.</p>
    </header>
    <div class="patient-columns">
      <section class="panel upload-panel" id="upload-ecg" aria-labelledby="upload-title" tabindex="-1">
        <h2 id="upload-title">Upload an ECG</h2>
        <p class="muted" id="requirements">Use paired WFDB files from the same recording.</p>
        <form id="upload">
          <div class="upload-drop">
            <span class="upload-icon" aria-hidden="true"></span>
            <strong>Header and signal files</strong>
            <p id="file-types">One .hea and one .dat file, up to 8 MiB each</p>
            <ul class="upload-files" aria-label="Selected files" hidden></ul>
            <label class="file-picker">
              <span>Choose files</span>
              <input type="file" multiple accept=".hea,.dat" id="pair" aria-describedby="requirements file-types pair-error">
            </label>
          </div>
          <label for="reviewer">Reviewing doctor</label>
          <select id="reviewer" aria-describedby="reviewer-status" required disabled>
            <option value="">Loading doctors…</option>
          </select>
          <p id="reviewer-status" class="field-hint" role="status"></p>
          <button class="primary" type="submit" disabled><span aria-hidden="true">↑</span><span id="upload-label">Upload recording</span></button>
          <p id="pair-error" class="notice" role="alert"></p>
        </form>
      </section>
      <section class="panel" id="recording-status" aria-labelledby="recording-history-title" tabindex="-1">
        <div class="section-title"><h2 id="recording-history-title">Recording history</h2><button type="button" id="refresh" class="quiet">Refresh</button></div>
        <div id="detail" aria-live="polite"></div>
        <div id="records"></div>
      </section>
    </div>`;
  const records = root.querySelector('#records');
  const detail = root.querySelector('#detail');
  const alert = root.querySelector('[role=alert]');
  if (id) root.querySelector('.patient-columns').classList.add('selected');
  const pair = root.querySelector('#pair');
  const filenames = root.querySelector('.upload-files');
  const form = root.querySelector('#upload');
  const reviewer = root.querySelector('#reviewer');
  const reviewerStatus = root.querySelector('#reviewer-status');
  const button = form.querySelector('button');
  const uploadLabel = root.querySelector('#upload-label');
  let files;
  let uploadKey;
  let loadingDoctors = false;
  function updateUploadButton() {
    button.disabled = !files || loadingDoctors || reviewer.disabled || !reviewer.value || pair.disabled;
  }
  async function loadDoctors() {
    if (loadingDoctors || pair.disabled) return;
    loadingDoctors = true;
    reviewer.disabled = true;
    updateUploadButton();
    try {
      const {doctors, assigned_doctor_id} = await api('/doctors');
      if (signal.aborted) return;
      const current = reviewer.value;
      reviewer.replaceChildren(new Option(
        doctors.length ? 'Choose a doctor' : 'No doctors available', '',
      ));
      for (const doctor of doctors) {
        const label = doctor.label + (doctor.id === assigned_doctor_id ? ' (assigned doctor)' : '');
        reviewer.add(new Option(label, doctor.id));
      }
      if (doctors.some(doctor => doctor.id === current)) reviewer.value = current;
      if (reviewer.value !== current) uploadKey = undefined;
      reviewerStatus.textContent = doctors.length
        ? ''
        : 'No doctors available. Select Refresh to try again.';
    } catch {
      if (signal.aborted) return;
      reviewer.replaceChildren(new Option('No doctors available', ''));
      uploadKey = undefined;
      reviewerStatus.textContent = 'Could not load doctors. Select Refresh to try again.';
    } finally {
      loadingDoctors = false;
      if (!signal.aborted) {
        reviewer.disabled = reviewer.options.length < 2;
        updateUploadButton();
      }
    }
  }
  function chooseFiles() {
    root.querySelector('#upload-ecg').scrollIntoView({block: 'start'});
    pair.focus({preventScroll: true});
    try {
      pair.showPicker();
    } catch {
      // Browsers may require a fresh click to open the native file chooser.
      // Keep the focused input visible so the patient can select files directly.
      pair.scrollIntoView({block: 'center'});
    }
  }
  let deleting = false;
  function deleteAction(record, repeat = false) {
    return action(repeat ? 'Upload repeat ECG' : 'Delete upload', async event => {
      if (deleting || pair.disabled) return;
      const message = repeat
        ? 'Delete ECG ' + record.id + ' and upload a new recording? This cannot be undone.'
        : 'Delete ECG ' + record.id + '? This removes it from doctor review and cannot be undone.';
      if (!window.confirm(message)) return;
      const control = event.currentTarget;
      deleting = true;
      control.disabled = true;
      try {
        await api('/recordings/' + encodeURIComponent(record.id), {method: 'DELETE'});
        if (!signal.aborted) {
          if (repeat) await navigate(undefined, 'repeat');
          else await navigate(record.id === id ? undefined : id);
        }
      } catch (error) {
        if (!signal.aborted) {
          alert.textContent = error.message;
          control.disabled = false;
        }
      } finally {
        deleting = false;
      }
    });
  }
  function rowAction(record) {
    if (record.status === 'Report ready') return action('View signed report', () => navigate(record.id, 'report'));
    const buttons = document.createDocumentFragment();
    if (record.status === 'Repeat ECG requested') buttons.append(deleteAction(record, true));
    buttons.append(deleteAction(record));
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
        detail.append(node('p', 'Your doctor requested a new ECG. Upload a new recording when it is available.'), deleteAction(item, true));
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
    if (!pair.disabled && !deleting) void loadDoctors();
    return refresh();
  };
  reviewer.onchange = () => { uploadKey = undefined; updateUploadButton(); };
  pair.onchange = () => {
    const selected = Array.from(pair.files);
    uploadKey = undefined;
    alert.textContent = '';
    files = selected.length ? validate(selected) : undefined;
    pair.setAttribute('aria-invalid', String(selected.length > 0 && !files));
    filenames.replaceChildren(...selected.map(file => node('li', file.name)));
    filenames.hidden = !selected.length;
    updateUploadButton();
  };
  function validate(selected) {
    const header = selected.find(file => file.name.endsWith('.hea'));
    const data = selected.find(file => file.name.endsWith('.dat'));
    if (selected.length !== 2 || !header || !data) {
      alert.textContent = selected.length === 1 && (header || data)
        ? 'Choose both files together: ' + selected[0].name + ' and ' + selected[0].name.slice(0, -4) + (header ? '.dat.' : '.hea.')
        : 'Choose both the .hea header and the .dat signal file.';
      return;
    }
    if (header.name.slice(0, -4) !== data.name.slice(0, -4)) {
      alert.textContent = 'Choose a header and signal file with the same recording name.';
      return;
    }
    if (selected.some(file => file.size === 0 || file.size > 8 * 1024 * 1024)) {
      alert.textContent = 'Choose two nonempty files, each no larger than 8 MiB.';
      return;
    }
    if (selected.some(file => !/^[A-Za-z0-9_-]{1,100}\.(hea|dat)$/.test(file.name))) {
      alert.textContent = 'Use a recording name of up to 100 letters, numbers, underscores or hyphens.';
      return;
    }
    return selected;
  }
  form.onsubmit = async (event) => {
    event.preventDefault();
    if (button.disabled || deleting || !files) return;
    alert.textContent = '';
    const reviewerWasDisabled = reviewer.disabled;
    button.disabled = true;
    uploadLabel.textContent = 'Uploading…';
    pair.disabled = true;
    reviewer.disabled = true;
    const body = new FormData();
    body.append('format', 'wfdb');
    body.append('doctor_id', reviewer.value);
    for (const file of files) body.append('files', file);
    try {
      uploadKey ??= crypto.randomUUID();
      const item = await api('/recordings', {method: 'POST', headers: {'Idempotency-Key': uploadKey}, body});
      if (!signal.aborted) await navigate(item.id);
    } catch (error) {
      if (!signal.aborted) {
        alert.textContent = error.message;
        uploadLabel.textContent = 'Upload recording';
        pair.disabled = false;
        reviewer.disabled = reviewerWasDisabled;
        updateUploadButton();
      }
    }
  };
  if (intent === 'repeat') chooseFiles();
  await Promise.all([refresh(), loadDoctors()]);
  if (signal.aborted) return;
  const timer = window.setInterval(refresh, 5000);
  signal.addEventListener('abort', () => clearInterval(timer), {once: true});
}
