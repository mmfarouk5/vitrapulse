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

export function recordingList(container, records, activeId, navigate, rowAction) {
  container.replaceChildren();
  if (!records.length) {
    container.append(node('p', 'No recordings yet.', 'muted'));
    return;
  }
  for (const record of records) {
    const link = node('a', undefined, 'record-link');
    link.href = '/?recording=' + encodeURIComponent(record.id);
    const status = node('strong', record.status, 'status');
    status.dataset.state = record.status;
    if (rowAction) {
      const symbol = node('span', undefined, 'record-symbol');
      symbol.setAttribute('aria-hidden', 'true');
      link.append(symbol);
    }
    const copy = node('span', undefined, 'record-copy');
    copy.append(node('strong', 'ECG ' + record.id, 'identifier'));
    if (record.created_at) {
      const date = node('time', new Date(record.created_at).toLocaleString(), 'record-date');
      date.dateTime = record.created_at;
      copy.append(date);
    }
    link.append(copy, status);
    const row = node('div', undefined, 'record-row');
    if (record.id === activeId) link.setAttribute('aria-current', 'page');
    link.onclick = (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      navigate(record.id);
    };
    row.append(link);
    const extra = rowAction?.(record);
    if (extra) {
      const actions = node('div', undefined, 'record-actions');
      actions.append(extra);
      row.append(actions);
    }
    container.append(row);
  }
}

export function reportView(report) {
  const section = node('section', undefined, 'report-body');
  section.setAttribute('aria-label', 'Signed report');
  section.append(node('h3', 'Signed report'), node('p', 'Version ' + report.version, 'muted'), node('p', report.findings, 'findings'));
  if (report.signer_name) section.append(node('p', 'Signed by ' + report.signer_name, 'muted'));
  const date = node('time', new Date(report.signed_at).toLocaleDateString(undefined, {dateStyle: 'long'}));
  date.dateTime = report.signed_at;
  const signedOn = node('p', 'Signed on ', 'muted');
  signedOn.append(date);
  section.append(signedOn);
  return section;
}
