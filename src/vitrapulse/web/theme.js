const key = 'vitrapulse.theme';
const system = matchMedia('(prefers-color-scheme: dark)');
const toggle = document.querySelector('#theme-toggle');
let preference;
try { preference = localStorage.getItem(key); } catch { /* Storage can be disabled. */ }

function apply(dark) {
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  toggle.setAttribute('aria-pressed', String(dark));
  toggle.setAttribute('aria-label', dark ? 'Switch to light mode' : 'Switch to dark mode');
  document.querySelector('#theme-icon').textContent = dark ? '☀' : '☾';
  document.querySelector('#theme-text').textContent = dark ? 'Light mode' : 'Dark mode';
  window.dispatchEvent(new Event('vitrapulse:themechange'));
}

apply(preference === 'dark' || (preference !== 'light' && system.matches));
toggle.onclick = () => {
  preference = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  try { localStorage.setItem(key, preference); } catch { /* Keep the choice for this page. */ }
  apply(preference === 'dark');
};
system.addEventListener('change', () => {
  if (!preference) apply(system.matches);
});
