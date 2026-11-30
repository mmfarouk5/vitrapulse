const steps = [
  {title: 'Upload your ECG', text: 'Choose a paired ECG recording and select your reviewing doctor.'},
  {title: 'Doctor review', text: 'Your doctor reviews the original signal and can use model scores to support the review.'},
  {title: 'Signed report', text: 'Read the report after your doctor has signed and released it.'},
];

export function homePreview(container, signal) {
  container.innerHTML = `
    <div class="home-intro">
      <h2>From ECG to signed report</h2>
      <p>Upload a recording, track its review, and read the signed report in one place.</p>
    </div>
    <div class="pulse-demo" aria-label="Interactive ECG workflow preview">
      <div class="demo-header"><span>Sample waveform</span><button class="demo-pause" type="button" aria-pressed="false">Pause animation</button></div>
      <div class="demo-chart" aria-hidden="true">
        <span class="demo-trace"></span><span class="demo-trace"></span><span class="demo-trace"></span>
        <div class="demo-scan"></div>
      </div>
      <p class="demo-caption">Illustrative signal</p>
      <div class="demo-steps" role="group" aria-label="Explore the review workflow">
        ${['Upload', 'Review', 'Report'].map((title, index) => `<button type="button" data-step="${index}" aria-pressed="${index === 0}">${title}</button>`).join('')}
      </div>
      <div class="demo-info" aria-live="polite"><strong></strong><p></p></div>
    </div>`;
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
    container.querySelector('.demo-info strong').textContent = step.title;
    container.querySelector('.demo-info p').textContent = step.text;
  }
  buttons.forEach((button, index) => button.onclick = () => select(index));
  select(0);
}
