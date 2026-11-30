export function renderSettings({root, user, signal, navigate, api, setLeaveGuard, onUpdate, onDelete, themeToggle}) {
  root.innerHTML = `
    <header class="settings-heading">
      <div><span class="eyebrow">Your workspace</span><h1>Settings</h1><p class="muted">Manage your display preferences and account.</p></div>
      <button id="back-workspace" type="button">Back to workspace</button>
    </header>
    <section class="panel appearance-panel" aria-labelledby="appearance-title">
      <div><h2 id="appearance-title">Appearance</h2><p class="muted">Choose the theme for this browser.</p></div>
    </section>
    <div class="settings-columns">
      <section class="panel profile-panel" aria-labelledby="profile-title">
        <div class="profile-heading"><span class="profile-icon" aria-hidden="true"></span><div><h2 id="profile-title">Personal details</h2><p class="muted">${user.role === 'doctor' ? 'Your name and email appear in the reviewing doctor list.' : 'Update your name and sign-in email.'}</p></div></div>
        <form id="profile-form" class="auth-form">
          <div><label for="display-name">Full name</label><input id="display-name" name="name" autocomplete="name" maxlength="100" required></div>
          <div><label for="profile-email">Email address</label><input id="profile-email" name="email" type="email" autocomplete="email" maxlength="254"><p class="field-hint">Use an email address you can access. This is also your sign-in email.</p></div>
          <div id="profile-password-field"><label for="profile-password"></label><input id="profile-password" name="password" type="password" maxlength="128"><p class="field-hint" id="profile-password-hint"></p></div>
          <div class="actions"><button type="submit" class="primary">Save changes</button><button id="reset-profile" type="button">Reset</button></div>
          <p id="profile-message" role="status"></p>
        </form>
      </section>
      <section class="panel danger-panel" aria-labelledby="danger-title">
        <span class="eyebrow danger-text">Danger zone</span><h2 id="danger-title">Delete account</h2>
        <p>Delete your profile and sign-in details permanently. You will lose access to this workspace on all devices.</p>
        <p class="muted">Clinical recordings, signed reports and audit records are retained. ${user.role === 'doctor' ? 'Finish all open ECG reviews before deleting your account.' : 'You will no longer be able to sign in to view your reports.'}</p>
        <button type="button" class="danger-button" id="delete-account">Delete account</button>
      </section>
    </div>
    <dialog id="delete-dialog" aria-labelledby="delete-title">
      <form class="auth-form" id="delete-form">
        <h2 id="delete-title">Permanently delete your account?</h2>
        <p class="muted">This cannot be undone. Your sign-in details will be removed, but clinical records will be retained.</p>
        <div id="delete-password-field"><label for="delete-password">Current password</label><input id="delete-password" name="password" type="password" autocomplete="current-password" maxlength="128"></div>
        <div class="actions"><button type="button" id="cancel-delete">Cancel</button><button type="submit" class="danger-button">Confirm deletion</button></div>
        <p class="notice" id="delete-message" role="alert"></p>
      </form>
    </dialog>`;
  root.querySelector('.appearance-panel').append(themeToggle);
  const form = root.querySelector('#profile-form');
  const submit = form.querySelector('[type=submit]');
  const reset = root.querySelector('#reset-profile');
  const message = root.querySelector('#profile-message');
  const dialog = root.querySelector('#delete-dialog');
  const deleteForm = root.querySelector('#delete-form');
  const confirmDelete = deleteForm.querySelector('[type=submit]');
  const cancelDelete = root.querySelector('#cancel-delete');
  const deleteButton = root.querySelector('#delete-account');
  const deleteMessage = root.querySelector('#delete-message');
  let account = user;
  let busy = false;

  function updatePasswordField() {
    const existing = Boolean(account.email);
    const adding = !existing && Boolean(form.elements.email.value.trim());
    const password = form.elements.password;
    form.elements.email.required = existing;
    root.querySelector('#profile-password-field').hidden = !existing && !adding;
    root.querySelector('[for=profile-password]').textContent = existing ? 'Current password' : 'New password';
    password.autocomplete = existing ? 'current-password' : 'new-password';
    password.required = existing || adding;
    password.minLength = existing ? 1 : 12;
    root.querySelector('#profile-password-hint').textContent = existing ? 'Confirm your identity before saving.' : 'Use at least 12 characters to enable email sign-in.';
    if (!existing && !adding) password.value = '';
  }
  function fill() {
    form.elements.name.value = account.name || '';
    form.elements.email.value = account.email || '';
    form.elements.password.value = '';
    root.querySelector('.profile-icon').textContent = (account.name || account.email || account.role).trim().slice(0, 1).toUpperCase();
    updatePasswordField();
  }
  function setBusy(value) {
    busy = value;
    for (const input of form.elements) input.disabled = value;
    deleteButton.disabled = value;
    confirmDelete.disabled = value;
    cancelDelete.disabled = value;
    deleteForm.elements.password.disabled = value;
    root.querySelector('#back-workspace').disabled = value;
  }
  function json(method, fields) {
    return {method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(fields)};
  }
  setLeaveGuard(() => !busy);
  root.querySelector('#back-workspace').onclick = () => navigate();
  form.elements.email.oninput = updatePasswordField;
  reset.onclick = () => { fill(); message.textContent = ''; };
  fill();

  form.onsubmit = async event => {
    event.preventDefault();
    if (busy) return;
    const fields = {name: form.elements.name.value.trim(), email: form.elements.email.value.trim() || null, password: form.elements.password.value || null};
    setBusy(true);
    submit.textContent = 'Saving…';
    message.textContent = '';
    try {
      account = await api('/auth/profile', json('PATCH', fields));
      if (signal.aborted) return;
      onUpdate(account);
      fill();
      message.className = 'success';
      message.textContent = 'Your changes have been saved.';
    } catch (error) {
      if (!signal.aborted) { message.className = 'notice'; message.textContent = error.message; }
    } finally {
      if (!signal.aborted) { setBusy(false); submit.textContent = 'Save changes'; }
    }
  };

  deleteButton.onclick = () => {
    deleteMessage.textContent = '';
    deleteForm.elements.password.value = '';
    deleteForm.elements.password.required = Boolean(account.email);
    root.querySelector('#delete-password-field').hidden = !account.email;
    dialog.showModal();
    cancelDelete.focus();
  };
  cancelDelete.onclick = () => dialog.close();
  dialog.oncancel = event => { if (busy) event.preventDefault(); };
  dialog.onclose = () => { deleteForm.elements.password.value = ''; };
  deleteForm.onsubmit = async event => {
    event.preventDefault();
    if (busy) return;
    const password = deleteForm.elements.password.value || null;
    setBusy(true);
    confirmDelete.textContent = 'Deleting…';
    deleteMessage.textContent = '';
    try {
      await api('/auth/account', json('DELETE', {password}));
      if (signal.aborted) return;
      dialog.close();
      onDelete();
    } catch (error) {
      if (!signal.aborted) deleteMessage.textContent = error.message;
    } finally {
      if (!signal.aborted) { setBusy(false); confirmDelete.textContent = 'Confirm deletion'; }
    }
  };
}
