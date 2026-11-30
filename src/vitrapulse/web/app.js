import './theme.js';
import {homePreview} from './home.js';
import {renderSettings} from './settings.js';

const workspace = document.querySelector('#workspace');
const authTheme = document.querySelector('#auth-theme');
const themeToggle = document.querySelector('#theme-toggle');
const roleLabel = document.querySelector('#role');
const logout = document.querySelector('#logout');
const settings = document.querySelector('#settings');
const workspaceNav = document.querySelector('.workspace-nav');
const listButton = document.querySelector('#workspace-list');
const taskButton = document.querySelector('#workspace-task');
const accountMenu = document.querySelector('#account-menu');
const accountMenuToggle = document.querySelector('#account-menu-toggle');
const accountActions = document.querySelector('#account-actions');
const accountName = document.querySelector('#account-name');
const accountAvatar = document.querySelector('#account-avatar');
const accountError = document.querySelector('#account-error');
const tokenKey = 'vitrapulse.session';
let controller;
let user;
let mayLeave;
let historyIndex = history.state?.index ?? 0;
history.replaceState({index: historyIndex}, '');
let restoringHistory = false;

function showAccountMenu(open) {
  accountMenuToggle.setAttribute('aria-expanded', String(open));
  accountActions.hidden = !open;
}

function closeAccountMenu() {
  if (accountActions.hidden) return;
  if (accountMenu.contains(document.activeElement)) accountMenuToggle.focus();
  showAccountMenu(false);
}

accountMenuToggle.onclick = () => showAccountMenu(accountActions.hidden);
accountMenu.addEventListener('keydown', event => {
  if (event.key === 'Escape' && accountMenuToggle.getAttribute('aria-expanded') === 'true') {
    event.preventDefault();
    closeAccountMenu();
  }
});
accountMenu.addEventListener('focusout', event => {
  if (event.relatedTarget && !accountMenu.contains(event.relatedTarget)) showAccountMenu(false);
});
document.addEventListener('click', event => {
  if (!accountMenu.contains(event.target)) showAccountMenu(false);
});

function clearSession() {
  sessionStorage.removeItem(tokenKey);
  user = null;
  accountMenu.hidden = true;
  showAccountMenu(false);
  workspaceNav.hidden = true;
  settings.removeAttribute('aria-current');
  accountName.textContent = '';
  accountName.hidden = true;
  accountError.textContent = '';
}

function nextView() {
  mayLeave = null;
  controller?.abort();
  controller = new AbortController();
  workspace.replaceChildren();
  return controller.signal;
}

async function request(path, options = {}) {
  const headers = new Headers(options.headers);
  headers.set('X-VitraPulse-Request', '1');
  if (user) headers.set('X-VitraPulse-Account', user.id);
  const token = sessionStorage.getItem(tokenKey);
  if (token && !headers.has('Authorization')) headers.set('Authorization', 'Bearer ' + token);
  const response = await fetch('/api' + path, {cache: 'no-store', ...options, headers});
  if (!response.ok) {
    const accountRequest = path.startsWith('/auth/');
    const requiresSession = !accountRequest || path === '/auth/profile' || path === '/auth/account';
    if (response.status === 401 && requiresSession && user && !options.signal?.aborted && token === sessionStorage.getItem(tokenKey)) {
      clearSession();
      login('Your session has ended. Sign in again.');
    }
    const detail = accountRequest ? (await response.json().catch(() => ({}))).detail : null;
    const message = detail || {
      400: 'Check the files and try again.',
      401: 'Sign in to continue.',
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

function login(message = '', registering = false, email = '', success = false) {
  const signal = nextView();
  authTheme.append(themeToggle);
  authTheme.hidden = false;
  workspace.className = 'auth-workspace';
  const title = registering ? 'Create an account' : 'Sign in';
  document.title = title + ' · VitraPulse';
  workspace.innerHTML = `
    <div class="auth-layout">
      <div class="auth-art"></div>
      <section class="panel login" aria-labelledby="auth-title">
        <h1 id="auth-title">${title}</h1>
        <p class="muted auth-intro">${registering ? 'Choose the workspace you need.' : 'Open your patient or doctor workspace.'}</p>
        <form id="email-form" class="auth-form">
          ${registering ? `
            <fieldset class="role-options">
              <legend>Account type</legend>
              <label><input type="radio" name="role" value="patient" checked><span>Patient</span></label>
              <label><input type="radio" name="role" value="doctor"><span>Doctor</span></label>
            </fieldset>
            <div><label for="name">Full name</label>
              <input id="name" name="name" autocomplete="name" maxlength="100" required></div>` : ''}
          <div><label for="email">Email address</label>
            <input id="email" name="email" type="email" autocomplete="username" maxlength="254" placeholder="you@example.com" required></div>
          <div><label for="password">Password</label>
            <div class="password-field">
              <input id="password" name="password" type="password" minlength="${registering ? '12' : '1'}" maxlength="128" autocomplete="${registering ? 'new-password' : 'current-password'}" ${registering ? 'aria-describedby="password-hint"' : ''} required>
              <button id="password-toggle" class="text-button" type="button" aria-controls="password">Show password</button>
            </div>
            ${registering ? '<p id="password-hint" class="field-hint">Use at least 12 characters.</p>' : ''}
          </div>
          ${registering ? `<div id="doctor-invitation" hidden>
            <label for="invitation">Doctor invitation code</label>
            <input id="invitation" name="invitation" maxlength="128" autocomplete="off" spellcheck="false" aria-describedby="invitation-hint" disabled>
            <p id="invitation-hint" class="field-hint">Use the code issued for your email address.</p>
          </div>` : ''}
          <button class="primary auth-submit" type="submit">${registering ? 'Create account' : 'Sign in'}</button>
          <p id="auth-message" class="${success ? 'success' : 'notice'}" role="${success ? 'status' : 'alert'}"></p>
        </form>
        <p class="auth-switch">${registering ? 'Already have an account?' : 'New to VitraPulse?'} <button id="switch-mode" class="text-button" type="button">${registering ? 'Sign in' : 'Create an account'}</button></p>
        ${registering ? '' : `
          <details class="token-access">
            <summary>Use an access token</summary>
            <form id="token-form" class="auth-form">
              <div><label for="token">Access token</label>
                <input id="token" type="password" autocomplete="off" required></div>
              <button class="quiet" type="submit">Sign in with token</button>
              <p class="notice" role="alert"></p>
            </form>
          </details>`}
      </section>
    </div>`;
  homePreview(workspace.querySelector('.auth-art'), signal);
  const form = workspace.querySelector('#email-form');
  const address = form.elements.email;
  address.value = email;
  const feedback = form.querySelector('#auth-message');
  feedback.textContent = message;
  const switchMode = workspace.querySelector('#switch-mode');
  let submitting = false;
  function setSubmitting(pending, button) {
    submitting = pending;
    switchMode.disabled = pending;
    button.disabled = pending;
  }
  switchMode.onclick = () => {
    login('', !registering, address.value);
    workspace.querySelector('#auth-title').setAttribute('tabindex', '-1');
    workspace.querySelector('#auth-title').focus();
  };
  const password = form.elements.password;
  const toggle = workspace.querySelector('#password-toggle');
  toggle.onclick = () => {
    const visible = password.type === 'password';
    password.type = visible ? 'text' : 'password';
    toggle.textContent = visible ? 'Hide password' : 'Show password';
  };
  if (registering) {
    form.querySelector('.role-options').onchange = () => {
      const doctor = form.elements.role.value === 'doctor';
      form.elements.invitation.disabled = !doctor;
      form.elements.invitation.required = doctor;
      workspace.querySelector('#doctor-invitation').hidden = !doctor;
    };
  }
  form.onsubmit = async event => {
    event.preventDefault();
    if (submitting) return;
    const name = form.elements.namedItem('name');
    if (name && !name.value.trim()) {
      feedback.textContent = 'Enter your full name.';
      name.focus();
      return;
    }
    if (form.elements.invitation?.required && !form.elements.invitation.value.trim()) {
      feedback.textContent = 'Enter your doctor invitation code.';
      form.elements.invitation.focus();
      return;
    }
    const button = form.querySelector('[type=submit]');
    const fields = Object.fromEntries(new FormData(form));
    setSubmitting(true, button);
    feedback.textContent = '';
    feedback.className = 'notice';
    feedback.setAttribute('role', 'alert');
    try {
      const account = await request(registering ? '/auth/register' : '/auth/login', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(fields), signal,
      });
      if (signal.aborted) return;
      sessionStorage.removeItem(tokenKey);
      user = account;
      await showWorkspace();
    } catch (error) {
      if (signal.aborted) return;
      feedback.textContent = error.message;
      setSubmitting(false, button);
    }
  };
  const tokenForm = workspace.querySelector('#token-form');
  if (tokenForm) tokenForm.onsubmit = async event => {
    event.preventDefault();
    if (submitting) return;
    const button = tokenForm.querySelector('button');
    const token = workspace.querySelector('#token').value.trim();
    setSubmitting(true, button);
    try {
      const account = await request('/me', {signal, headers: {Authorization: 'Bearer ' + token}});
      if (signal.aborted) return;
      sessionStorage.setItem(tokenKey, token);
      user = account;
      await showWorkspace();
    } catch (error) {
      if (signal.aborted) return;
      clearSession();
      tokenForm.querySelector('[role=alert]').textContent = error.status === 401
        ? 'Check your access token and try again.' : error.message;
      setSubmitting(false, button);
    }
  };
}

async function navigate(id, intent, view) {
  if (mayLeave && !await mayLeave()) return;
  const url = new URL(location.href);
  if (id) url.searchParams.set('recording', id);
  else url.searchParams.delete('recording');
  if (view === 'settings') url.searchParams.set('view', 'settings');
  else url.searchParams.delete('view');
  if (url.href !== location.href) history.pushState({index: ++historyIndex}, '', url);
  return showWorkspace(intent);
}

function focusWorkspaceSection(id) {
  const section = workspace.querySelector('#' + id);
  if (!section) return;
  workspace.querySelector('[data-nav-current]')?.removeAttribute('data-nav-current');
  section.setAttribute('data-nav-current', '');
  for (const button of [listButton, taskButton]) {
    if (button.dataset.section === id) button.setAttribute('aria-current', 'location');
    else button.removeAttribute('aria-current');
  }
  const focus = section.querySelector('#pair:enabled') || section;
  focus.focus({preventScroll: true});
  section.scrollIntoView({block: 'start'});
}

async function showWorkspace(intent) {
  const signal = nextView();
  const params = new URL(location.href).searchParams;
  const id = params.get('recording');
  const doctor = user.role === 'doctor';
  if (!doctor && user.role !== 'patient') {
    clearSession();
    login('This account cannot access the workspace.');
    return;
  }
  authTheme.hidden = true;
  roleLabel.textContent = doctor ? 'Doctor workspace' : 'Patient workspace';
  accountMenu.hidden = false;
  showAccountMenu(false);
  showAccountName();
  const inSettings = params.get('view') === 'settings';
  workspaceNav.hidden = !inSettings;
  listButton.textContent = doctor ? 'Queue' : 'Records';
  taskButton.textContent = doctor ? 'Recording review' : 'Upload ECG';
  const listSection = doctor ? 'assigned-queue' : 'recording-status';
  const taskSection = doctor ? 'case' : 'upload-ecg';
  for (const [button, target] of [[listButton, listSection], [taskButton, taskSection]]) {
    button.dataset.section = target;
    button.removeAttribute('aria-current');
    button.onclick = () => {
      if (inSettings || (doctor && target === taskSection && !id)) return navigate(id, target);
      focusWorkspaceSection(target);
    };
  }
  if (inSettings) settings.setAttribute('aria-current', 'page');
  else settings.removeAttribute('aria-current');
  workspace.className = doctor ? 'doctor-workspace' : 'patient-workspace';
  document.title = roleLabel.textContent + ' · VitraPulse';
  if (inSettings) {
    workspace.className = 'settings-workspace';
    document.title = 'Settings · VitraPulse';
    renderSettings({root: workspace, user, signal, navigate, themeToggle,
      api: (path, options = {}) => request(path, {...options, signal}),
      setLeaveGuard: guard => { mayLeave = guard; },
      onUpdate: updated => { user = {...user, ...updated}; showAccountName(); },
      onDelete: () => {
        clearSession();
        history.replaceState({index: historyIndex}, '', '/');
        login('Your account has been deleted.', false, '', true);
      },
    });
    return;
  }
  try {
    const module = doctor ? await import('./doctor.js') : await import('./patient.js');
    if (signal.aborted) return;
    const rendering = module.render({
      root: workspace, id, user, signal, navigate, intent, setLeaveGuard: guard => { mayLeave = guard; },
      api: (path, options = {}) => request(path, {...options, signal}),
    });
    workspaceNav.hidden = false;
    const jump = [listSection, taskSection].includes(intent);
    if (!doctor && jump) focusWorkspaceSection(intent);
    await rendering;
    if (doctor && jump && !signal.aborted) focusWorkspaceSection(id ? intent : listSection);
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

function showAccountName() {
  accountName.textContent = user.name || '';
  accountName.hidden = !user.name;
  accountName.title = user.name || '';
  accountAvatar.textContent = (user.name || user.role).trim().split(/\s+/).slice(0, 2)
    .map(name => Array.from(name)[0]).join('').toUpperCase();
}

settings.onclick = () => {
  closeAccountMenu();
  if (settings.getAttribute('aria-current') !== 'page') navigate(undefined, undefined, 'settings');
};

logout.onclick = async () => {
  closeAccountMenu();
  if (mayLeave && !await mayLeave()) return;
  logout.disabled = true;
  try {
    await request('/auth/logout', {method: 'POST'});
  } catch (error) {
    accountError.textContent = error.message;
    return;
  } finally {
    logout.disabled = false;
  }
  clearSession();
  history.replaceState({index: historyIndex}, '', '/');
  login();
};
document.querySelector('.brand').onclick = event => {
  if (!user || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  navigate();
};
window.addEventListener('popstate', async event => {
  if (restoringHistory) {
    restoringHistory = false;
    return;
  }
  const targetIndex = event.state?.index ?? 0;
  if (mayLeave && !await mayLeave()) {
    restoringHistory = true;
    history.go(historyIndex - targetIndex);
    return;
  }
  historyIndex = targetIndex;
  if (user) showWorkspace();
  else login();
});
try {
  user = await request('/me');
  await showWorkspace();
} catch (error) {
  const hadToken = !!sessionStorage.getItem(tokenKey);
  clearSession();
  if (hadToken && error.status === 401) {
    try { user = await request('/me'); } catch { /* Sign-in screen handles a missing session. */ }
  }
  if (user) await showWorkspace();
  else login(error.status === 401 ? '' : error.message);
}
