export function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

export function action(text, handler, className = 'quiet') {
  const button = node('button', text, className);
  button.type = 'button';
  button.onclick = handler;
  return button;
}

export function recordingList(container, records, activeId, navigate) {
  container.replaceChildren();
  if (!records.length) {
    container.append(node('p', 'No recordings yet.', 'muted'));
    return;
  }
  for (const record of records) {
    const link = node('a', undefined, 'record-link');
    link.href = '/?recording=' + encodeURIComponent(record.id);
    link.append(node('span', 'ECG ' + record.id, 'identifier'), node('span', record.status, 'status'));
    if (record.id === activeId) link.setAttribute('aria-current', 'page');
    link.onclick = (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      navigate(record.id);
    };
    container.append(link);
  }
}

export function reportView(report) {
  const section = node('section', undefined, 'report-body');
  section.setAttribute('aria-label', 'Signed report');
  section.append(node('h3', 'Signed report'), node('p', 'Version ' + report.version, 'muted'), node('p', report.findings, 'findings'));
  if (report.author) section.append(node('p', 'Signed by ' + report.author, 'muted'));
  return section;
}
