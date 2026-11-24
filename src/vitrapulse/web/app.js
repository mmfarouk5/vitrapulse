const workspace = document.querySelector('#workspace');
const roleLabel = document.querySelector('#role');
const logout = document.querySelector('#logout');
const tokenKey = 'vitrapulse.session';
let controller;
let user;

function clearSession() {
  sessionStorage.removeItem(tokenKey);
  user = null;
  roleLabel.textContent = '';
  logout.hidden = true;
}

function nextView() {
  controller?.abort();
  controller = new AbortController();
  workspace.replaceChildren();
  return controller.signal;
}

async function request(path, options = {}) {
  const headers = new Headers(options.headers);
  const token = sessionStorage.getItem(tokenKey);
  if (token) headers.set('Authorization', 'Bearer ' + token);
  const response = await fetch('/api' + path, {cache: 'no-store', ...options, headers});
  if (!response.ok) {
    if (response.status === 401 && user && token === sessionStorage.getItem(tokenKey)) {
      clearSession();
      login('Your session has ended. Sign in again.');
    }
    const message = {
      400: 'Check the files and try again.',
      401: 'Check your access token and try again.',
      403: 'You do not have access to this recording.',
      404: 'This recording or report is unavailable.',
      409: 'The recording has changed. Refresh and try again.',
      413: 'This upload is too large.',
      415: 'This file format is unsupported.',
      422: 'Check the required fields and try again.',
    }[response.status] || 'The request could not be completed. Try again.';
    throw Object.assign(new Error(message), {status: response.status});
  }
  return response.status === 204 ? null : response.json();
}

function login(message = '') {
  const signal = nextView();
  document.title = 'Sign in · VitraPulse';
  workspace.innerHTML = `
    <section class="login panel">
      <h1>Sign in</h1>
      <p class="muted">Enter your access token to open your workspace.</p>
      <form>
        <label for="token">Access token</label>
        <input id="token" type="password" autocomplete="current-password" required>
        <button class="primary" type="submit">Sign in</button>
        <p class="notice" role="alert"></p>
      </form>
    </section>`;
  workspace.querySelector('[role=alert]').textContent = message;
  workspace.querySelector('form').onsubmit = async (event) => {
    event.preventDefault();
    const button = event.currentTarget.querySelector('button');
    button.disabled = true;
    sessionStorage.setItem(tokenKey, workspace.querySelector('#token').value.trim());
    try {
      user = await request('/me', {signal});
      if (!signal.aborted) await showWorkspace();
    } catch (error) {
      if (signal.aborted) return;
      clearSession();
      workspace.querySelector('[role=alert]').textContent = error.message;
      button.disabled = false;
    }
  };
}

function navigate(id) {
  const url = new URL(location.href);
  if (id) url.searchParams.set('recording', id);
  else url.searchParams.delete('recording');
  if (url.href !== location.href) history.pushState({}, '', url);
  return showWorkspace();
}

async function showWorkspace() {
  const signal = nextView();
  const id = new URL(location.href).searchParams.get('recording');
  const doctor = user.role === 'doctor';
  if (!doctor && user.role !== 'patient') {
    clearSession();
    login('This account cannot access the workspace.');
    return;
  }
  roleLabel.textContent = doctor ? 'Doctor workspace' : 'Patient workspace';
  logout.hidden = false;
  document.title = roleLabel.textContent + ' · VitraPulse';
  try {
    const module = doctor ? await import('./doctor.js') : await import('./patient.js');
    if (signal.aborted) return;
    await module.render({
      root: workspace, id, user, signal, navigate,
      api: (path, options = {}) => request(path, {...options, signal}),
    });
  } catch (error) {
    if (!signal.aborted) {
      const notice = document.createElement('p');
      notice.className = 'notice';
      notice.setAttribute('role', 'alert');
      notice.textContent = error.message;
      workspace.append(notice);
    }
  }
}

logout.onclick = () => {
  clearSession();
  history.replaceState({}, '', '/');
  login();
};
window.addEventListener('popstate', () => user ? showWorkspace() : login());
if (sessionStorage.getItem(tokenKey)) {
  try {
    user = await request('/me');
    await showWorkspace();
  } catch (error) {
    clearSession();
    login(error.message);
  }
} else login();
