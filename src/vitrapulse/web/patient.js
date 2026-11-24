import {action, node, recordingList, reportView} from './common.js';

export async function render({root, api, id, navigate, signal}) {
  root.innerHTML = `
    <h1>My recordings</h1>
    <div class="patient-columns">
      <section class="panel">
        <h2>Upload an ECG</h2>
        <p class="muted" id="requirements">Choose the WFDB header (.hea) and signal (.dat) from the same recording. Each file can be up to 8 MiB.</p>
        <form id="upload">
          <label for="pair">Recording files</label>
          <input type="file" multiple accept=".hea,.dat" id="pair" aria-describedby="requirements">
          <button class="primary" type="submit">Upload recording</button>
          <p class="notice" role="alert"></p>
        </form>
      </section>
      <section class="panel">
        <div class="section-title"><h2>Recording status</h2><button type="button" id="refresh" class="quiet">Refresh</button></div>
        <div id="records"></div>
        <div id="detail" aria-live="polite"></div>
      </section>
    </div>`;
  const records = root.querySelector('#records');
  const detail = root.querySelector('#detail');
  const alert = root.querySelector('[role=alert]');
  let displayedStatus;
  let refreshing = false;
  const path = '/recordings/' + encodeURIComponent(id);
  async function refresh() {
    if (refreshing) return;
    refreshing = true;
    try {
      const list = await api('/recordings');
      if (signal.aborted) return;
      recordingList(records, list, id, navigate);
      if (!id) return;
      const item = await api(path);
      if (signal.aborted || item.status === displayedStatus) return;
      displayedStatus = item.status;
      detail.replaceChildren(node('h3', item.status));
      if (item.status === 'Report ready') {
        const open = action('Open signed report', async () => {
          open.disabled = true;
          try {
            const report = await api(path + '/report');
            if (!signal.aborted) detail.replaceChildren(node('h3', item.status), reportView(report));
          } catch (error) {
            if (!signal.aborted) {
              alert.textContent = error.message;
              open.disabled = false;
            }
          }
        });
        detail.append(open);
      } else if (item.status === 'Repeat ECG requested') {
        detail.append(node('p', 'Your doctor requested a new ECG. Upload a new recording when it is available.'));
      }
    } catch (error) {
      if (!signal.aborted) detail.replaceChildren(node('p', error.message, 'notice'));
    } finally {
      refreshing = false;
    }
  }
  root.querySelector('#refresh').onclick = refresh;
  let uploadKey;
  root.querySelector('#pair').onchange = () => { uploadKey = undefined; };
  root.querySelector('#upload').onsubmit = async (event) => {
    event.preventDefault();
    alert.textContent = '';
    const files = Array.from(root.querySelector('#pair').files);
    const header = files.find(file => file.name.endsWith('.hea'));
    const data = files.find(file => file.name.endsWith('.dat'));
    if (files.length !== 2 || !header || !data) {
      alert.textContent = 'Choose both the .hea header and the .dat signal file.';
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
    const button = event.currentTarget.querySelector('button');
    button.disabled = true;
    const body = new FormData();
    body.append('format', 'wfdb');
    for (const file of files) body.append('files', file);
    try {
      uploadKey ??= crypto.randomUUID();
      const item = await api('/recordings', {method: 'POST', headers: {'Idempotency-Key': uploadKey}, body});
      if (!signal.aborted) await navigate(item.id);
    } catch (error) {
      if (!signal.aborted) {
        alert.textContent = error.message;
        button.disabled = false;
      }
    }
  };
  await refresh();
  if (signal.aborted) return;
  const timer = window.setInterval(refresh, 5000);
  signal.addEventListener('abort', () => clearInterval(timer), {once: true});
}
