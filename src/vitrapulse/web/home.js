const steps = [
  {title: 'Upload your ECG', text: 'Choose a paired ECG recording and select your reviewing doctor.', symbol: '01'},
  {title: 'Doctor review', text: 'Your doctor reviews the original signal and can use model scores to support the review.', symbol: '02'},
  {title: 'Signed report', text: 'Read the report after your doctor has signed and released it.', symbol: '03'},
];

export function homePreview(container, signal) {
  container.innerHTML = `
    <div class="home-intro">
      <span class="home-eyebrow"><span class="live-dot"></span> ECG review workspace</span>
      <h2>From ECG upload<br>to signed report.</h2>
      <p>One shared workflow for patients and doctors.</p>
    </div>
    <div class="pulse-demo" aria-label="Interactive ECG workflow preview">
      <div class="demo-header"><span><span class="live-dot"></span> Interactive preview</span><button class="demo-pause" type="button" aria-pressed="false">Pause animation</button></div>
      <div class="demo-chart" aria-hidden="true">
        <svg viewBox="0 0 480 120" preserveAspectRatio="xMidYMid meet">
          <defs><linearGradient id="trace-light"><stop stop-color="#a78bfa" stop-opacity=".25"/><stop offset=".6" stop-color="#c8b6ff"/><stop offset="1" stop-color="#77f5da"/></linearGradient></defs>
          <path class="demo-trace" d="M0 65 H40 Q54 43 68 65 H90 L100 77 L112 12 L125 105 L138 65 H158 Q176 33 194 65 H240 H270 Q284 43 298 65 H320 L330 77 L342 12 L355 105 L368 65 H388 Q406 33 424 65 H480" fill="none" stroke="url(#trace-light)" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>
        </svg>
        <div class="demo-scan"></div>
      </div>
      <p class="demo-caption">Illustrative signal only · no patient data</p>
      <div class="demo-steps" role="group" aria-label="Explore the review workflow">
        ${['Upload', 'Review', 'Report'].map((title, index) => `<button type="button" data-step="${index}" aria-pressed="${index === 0}"><span>0${index + 1}</span>${title}</button>`).join('')}
      </div>
      <div class="demo-info" aria-live="polite"><span class="demo-number" aria-hidden="true">01</span><div><strong></strong><p></p></div></div>
    </div>
    <div class="home-footer"><span>12-lead ECG</span><span>Doctor-reviewed reports</span></div>`;
  const demo = container.querySelector('.pulse-demo');
  const pause = container.querySelector('.demo-pause');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  function setPaused(paused) {
    demo.classList.toggle('paused', paused);
    pause.setAttribute('aria-pressed', String(paused));
    pause.textContent = paused ? 'Play animation' : 'Pause animation';
  }
  setPaused(motion.matches);
  pause.onclick = () => setPaused(!demo.classList.contains('paused'));
  motion.addEventListener('change', () => setPaused(motion.matches), {signal});
  const buttons = [...container.querySelectorAll('[data-step]')];
  function select(index) {
    const step = steps[index];
    buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
    container.querySelector('.demo-number').textContent = step.symbol;
    container.querySelector('.demo-info strong').textContent = step.title;
    container.querySelector('.demo-info p').textContent = step.text;
  }
  buttons.forEach((button, index) => button.onclick = () => select(index));
  select(0);
}
