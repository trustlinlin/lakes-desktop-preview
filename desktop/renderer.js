const byId = id => document.getElementById(id);
const statuses = { pending: '待开始', queued: '排队中', running: '处理中', updating: '更新阈值', done: '已完成', failed: '失败', cancelled: '已取消' };
let jobs = [];
let selected;
let request = 0;
let rendered = '';
let offset = { x: 0, y: 0 };
let previewJob;
let zoom = 1;
const checkedJobs = new Set();
let failedExports;
let thresholdResultKey;
let modelName;
let albumVisible = false;
let albumPage = 0;
let lastViewedImage;
const albumGrid = byId('album-grid');

function sizePreview() {
  const image = byId('preview');
  const base = byId('base-preview');
  const viewport = byId('viewport');
  if (!image.naturalWidth || byId('image-stack').hidden) return;
  const availableWidth = Math.max(1, viewport.clientWidth - 24);
  const availableHeight = Math.max(1, viewport.clientHeight - 24);
  const scale = Math.min(availableWidth / image.naturalWidth, availableHeight / image.naturalHeight) * zoom;
  const width = `${image.naturalWidth * scale}px`;
  const height = `${image.naturalHeight * scale}px`;
  for (const layer of [image, base]) { layer.style.width = width; layer.style.height = height; }
  byId('image-stack').style.transform = `translate(${offset.x}px, ${offset.y}px) translate(-50%, -50%)`;
}

async function safe(operation) {
  byId('notice').textContent = '';
  try { return await operation(); }
  catch (error) { byId('notice').textContent = error.message; }
}
function reportImport(result) {
  if (!result) return;
  const notes = [result.scanned === undefined ? `新增 ${result.added} 张影像` : `检测到 ${result.scanned} 个候选文件，新增 ${result.added} 张影像`];
  if (result.duplicates.length) notes.push(`跳过重复 ${result.duplicates.length} 幅`);
  if (result.rejected.length) notes.push(result.rejected.join('；'));
  const summary = byId(result.scanned === undefined ? 'notice' : 'scan-summary');
  summary.hidden = false;
  summary.textContent = notes.join('。');
}
function adjacentImage(step) {
  const index = jobs.findIndex(job => job.id === selected);
  for (let i = index + step; i >= 0 && i < jobs.length; i += step) {
    if (['done', 'updating'].includes(jobs[i].status)) return jobs[i];
  }
}

function selectAdjacent(step) {
  const job = adjacentImage(step);
  if (job) { selected = job.id; render(); }
}

function showResultThreshold(value) {
  const label = Number(value).toFixed(2);
  byId('result-threshold').value = label;
  byId('result-threshold-value').value = label;
}

async function renderPreview() {
  byId('previous-image').disabled = !adjacentImage(-1);
  byId('next-image').disabled = !adjacentImage(1);
  const job = jobs.find(item => item.id === selected);
  byId('result').textContent = job?.name || '推理结果';
  byId('details').textContent = job?.status === 'done'
    ? `水体 ${(job.area / 1e6).toLocaleString('zh-CN', { maximumFractionDigits: 4 })} km² · ${job.modelName} · 阈值 ${Number(job.threshold).toFixed(2)} · ${job.deviceName || ''}`
    : [job?.deviceName, job?.stage, job?.message === job?.stage ? '' : job?.message].filter(Boolean).join(' · ');
  const ready = ['done', 'updating'].includes(job?.status);
  const resultKey = ready ? `${job.id}:${job.threshold}` : '';
  if (resultKey && thresholdResultKey !== resultKey) {
    thresholdResultKey = resultKey;
    showResultThreshold(job.threshold);
  }
  for (const id of ['original', 'png', 'zip', 'fit', 'zoom-in', 'zoom-out', 'apply-threshold']) byId(id).disabled = !ready;
  for (const id of ['result-threshold', 'apply-threshold', 'rerun', 'png', 'zip']) {
    byId(id).disabled = job?.status !== 'done';
  }
  byId('placeholder').hidden = ready;
  byId('image-stack').hidden = !ready;
  const minimum = byId('scene-min-pixels');
  minimum.disabled = !ready;
  minimum.placeholder = ready ? '跟随全局（' + job.minPixels + '）' : '跟随全局';
  if (minimum.dataset.job !== job?.id || document.activeElement !== minimum) {
    minimum.value = job?.minPixelsOverride ?? '';
  }
  minimum.dataset.job = job?.id ?? '';
  byId('reset-min-pixels').disabled = !ready || job.minPixelsOverride == null;
  const key = ready ? [job.id, job.previewRevision, job.minPixels].join(':') : '';
  if (key === rendered) return;
  rendered = key;
  const token = ++request;
  const image = byId('preview');
  const base = byId('base-preview');
  image.removeAttribute('src');
  base.removeAttribute('src');
  for (const layer of [image, base]) { layer.style.width = ''; layer.style.height = ''; }
  if (previewJob !== job?.id) { previewJob = job?.id; fitPreview(); }
  byId('image-stack').classList.toggle('show-original', byId('original').checked);
  if (!ready) return;
  try {
    const pair = await window.lakes.previewPair(job.id);
    if (token === request && pair) { base.src = pair.base; image.src = pair.prediction; }
  } catch (error) {
    if (token === request) {
      rendered = '';
      throw error;
    }
  }
}
function render() {
  const count = status => jobs.filter(job => job.status === status).length;
  byId('queue-summary').textContent = `共 ${jobs.length} 张 · 已完成 ${count('done')} · 待开始 ${count('pending')} · 排队 ${count('queued')} · 处理中 ${count('running') + count('updating')} · 失败 ${count('failed')} · 已取消 ${count('cancelled')}`;
  const pending = count('pending');
  byId('start-pending').hidden = pending === 0;
  byId('start-pending').textContent = `开始推理（${pending} 张）`;
  const recoverable = jobs.filter(job => job.status === 'cancelled' && job.resumeStatus).length;
  byId('resume-all').hidden = recoverable === 0;
  byId('resume-all').textContent = `恢复执行（${recoverable} 张）`;
  byId('cancel-all').disabled = !jobs.some(job => ['pending', 'queued', 'running', 'updating'].includes(job.status));
  byId('empty').hidden = jobs.length > 0;
  const focused = document.activeElement;
  const focusRow = focused?.closest('#queue li');
  const focusIndex = focusRow ? [...focusRow.children].indexOf(focused) : -1;
  const queue = byId('queue');
  queue.replaceChildren(...jobs.map(job => {
    const row = document.createElement('li');
    row.dataset.id = job.id;
    const select = document.createElement('input');
    select.type = 'checkbox'; select.checked = checkedJobs.has(job.id);
    select.setAttribute('aria-label', `选择 ${job.name}`);
    select.onchange = () => { select.checked ? checkedJobs.add(job.id) : checkedJobs.delete(job.id); updateBulk(); if (albumVisible) renderAlbum(); };
    row.append(select);
    const button = document.createElement('button');
    button.className = 'job';
    button.textContent = job.name;
    button.setAttribute('aria-pressed', job.id === selected);
    const status = document.createElement('span');
    status.textContent = `${statuses[job.status]}${job.stage ? ` · ${job.stage}` : ''}`;
    button.append(status);
    button.onclick = () => { selected = job.id; if (albumVisible) showView(false); else render(); };
    row.append(button);
    const operation = ['failed', 'cancelled'].includes(job.status) ? 'retry'
      : ['pending', 'queued', 'running', 'updating'].includes(job.status) ? 'cancel' : null;
    if (operation) {
      const action = document.createElement('button');
      action.className = 'action';
      action.textContent = operation === 'retry' ? '重试' : '取消';
      action.onclick = () => safe(() => window.lakes[operation](job.id));
      row.append(action);
    }
    if (job.status === 'failed' && (job.actualDevice || job.device) !== 'cpu') {
      const fallback = document.createElement('button');
      fallback.className = 'action';
      fallback.textContent = '使用 CPU 重试';
      fallback.onclick = () => safe(() => window.lakes.retry(job.id, 'cpu'));
      row.append(fallback);
    }
    return row;
  }));
  if (focusIndex >= 0) {
    const replacement = [...queue.children].find(row => row.dataset.id === focusRow.dataset.id);
    (replacement?.children[focusIndex] || replacement?.querySelector('button'))?.focus({ preventScroll: true });
  }
  checkedJobs.forEach(id => { if (!jobs.some(job => job.id === id)) checkedJobs.delete(id); });
  updateBulk();
  if (albumVisible) renderAlbum();
  else void safe(renderPreview);
}
function updateBulk() {
  const count = checkedJobs.size;
  for (const id of ['bulk-rerun', 'bulk-png', 'bulk-zip']) {
    byId(id).disabled = !jobs.some(job => checkedJobs.has(job.id) && job.status === 'done');
  }
  byId('bulk-remove').disabled = count === 0;
  const selectAll = byId('select-all');
  selectAll.checked = jobs.length > 0 && count === jobs.length;
  selectAll.indeterminate = count > 0 && count < jobs.length;
}
window.lakes.onJobs(next => { jobs = next; if (!jobs.some(job => job.id === selected)) selected = jobs[0]?.id; render(); });
function showModel(model) {
  modelName = model.name;
  showDefaultThreshold(model.threshold);
}
function showDefaultThreshold(value) {
  const label = Number(value).toFixed(2);
  byId('threshold').value = label;
  byId('threshold-value').value = label;
  byId('model-label').textContent = `${modelName} · 全局阈值 ${label}`;
}
window.lakes.getModel().then(showModel);
window.lakes.onModel(showModel);
const preferences = byId('preferences');
function showDevices(report) {
  const list = byId('device-list');
  const options = [new Option('自动（推荐）', 'auto'), ...report.devices.map(device => {
    const option = new Option(device.name + (device.available ? '' : ' · 不可用'), device.id);
    option.disabled = !device.available;
    return option;
  })];
  list.replaceChildren(...options);
  list.value = report.selected;
  list.disabled = false;
  const label = report.warning || `${report.selected === 'auto' ? '自动选择' : '已选择'}：${report.resolved.name}`;
  byId('device-label').textContent = `后续任务设备 · ${label}`;
  byId('device-status').textContent = label;
  byId('device-reasons').replaceChildren(...report.devices.filter(device => !device.available).map(device => {
    const item = document.createElement('li');
    item.textContent = `${device.name}：${device.reason}`;
    return item;
  }));
}
async function refreshDevices(refresh = false) {
  byId('refresh-devices').disabled = true;
  byId('device-list').disabled = true;
  byId('device-status').textContent = '正在检测推理设备…';
  try { showDevices(await window.lakes.getDevices(refresh)); }
  catch (error) {
    byId('device-status').textContent = error.message;
    byId('device-label').textContent = '设备检测失败，请在设置中重新检测';
  } finally { byId('refresh-devices').disabled = false; }
}
window.lakes.onDevice(showDevices);
void refreshDevices();
byId('refresh-devices').onclick = () => refreshDevices(true);
byId('device-list').onchange = () => updatePreference(async () => {
  const value = byId('device-list').value;
  byId('device-list').disabled = true;
  byId('refresh-devices').disabled = true;
  try {
    showDevices(await window.lakes.setDevice(value));
    return '推理设备已保存，将用于之后加入队列的任务';
  } finally { await refreshDevices(); }
});
async function refreshModels() {
  const { current, models } = await window.lakes.listModels();
  const options = models.map(model => new Option(model.name, model.path));
  if (!models.some(model => model.path === current)) options.unshift(new Option('当前权重（目录外）', current));
  const list = byId('model-list');
  list.replaceChildren(...options);
  list.value = current;
}
byId('model-list').onchange = () => updatePreference(async () => {
  try {
    const model = await window.lakes.selectModel(byId('model-list').value);
    return `已选用 ${model.name}`;
  } finally { await refreshModels(); }
});
byId('open-settings').onclick = () => safe(async () => {
  const directories = await window.lakes.getDirectories();
  for (const [kind, directory] of Object.entries(directories)) byId('directory-' + kind).textContent = directory;
  byId('preferences-status').textContent = '';
  await refreshModels();
  preferences.showModal();
  void refreshDevices();
});
byId('close-settings').onclick = () => preferences.close();
async function updatePreference(action) {
  const status = byId('preferences-status');
  try { status.textContent = await action() || ''; }
  catch (error) { status.textContent = error.message; }
}
for (const button of document.querySelectorAll('[data-directory]')) {
  button.onclick = () => updatePreference(async () => {
    const kind = button.dataset.directory;
    const directory = await window.lakes.chooseDirectory(kind);
    if (directory) {
      byId('directory-' + kind).textContent = directory;
      if (kind === 'model') await refreshModels();
    }
    return directory && '默认目录已保存';
  });
}
byId('choose-model').onclick = () => updatePreference(async () => {
  const model = await window.lakes.chooseModel();
  if (model) await refreshModels();
  return model && `已校验并选用 ${model.name}`;
});
byId('threshold').oninput = () => { byId('threshold-value').value = Number(byId('threshold').value).toFixed(2); };
byId('threshold').onchange = () => safe(async () => {
  const value = await window.lakes.setThreshold(byId('threshold').value);
  showDefaultThreshold(value);
});
byId('global-min-pixels').onchange = event => safe(async () => {
  const input = event.target;
  try { input.value = await window.lakes.setMinPixels(null, input.value); }
  catch (error) { input.value = input.defaultValue; throw error; }
  input.defaultValue = input.value;
});
byId('scene-min-pixels').onchange = event => safe(async () => {
  const input = event.target;
  const job = jobs.find(item => item.id === selected);
  if (!job) return;
  try {
    if (!input.validity.valid) throw new Error('最小面积请输入大于等于 1 的整数');
    await window.lakes.setMinPixels(job.id, input.value || null);
  }
  catch (error) { input.value = job.minPixelsOverride ?? ''; throw error; }
});
byId('reset-min-pixels').onclick = () => safe(async () => {
  const id = selected;
  await window.lakes.setMinPixels(id, null);
  if (selected === id) byId('scene-min-pixels').value = '';
});
byId('preview').addEventListener('error', () => {
  if (byId('preview').hasAttribute('src')) {
    byId('notice').textContent = '掩膜预览加载失败，请切换影像后重试。';
  }
});
byId('start-pending').onclick = () => safe(async () => {
  const count = await window.lakes.startPending();
  byId('scan-summary').hidden = true;
  byId('notice').textContent = `已将 ${count} 张影像加入推理队列`;
});
byId('resume-all').onclick = () => safe(async () => {
  const { queued, pending } = await window.lakes.resumeAll();
  byId('notice').textContent = pending ? `恢复排队 ${queued} 张 · 待手动开始 ${pending} 张` : `恢复排队 ${queued} 张`;
});
byId('cancel-all').onclick = () => safe(async () => {
  await window.lakes.cancelAll();
  byId('scan-summary').hidden = true;
  byId('notice').textContent = '已取消等待任务，并向当前任务发出停止请求';
});
byId('previous-image').onclick = () => selectAdjacent(-1);
byId('next-image').onclick = () => selectAdjacent(1);
byId('result-threshold').oninput = event => showResultThreshold(event.target.value);
byId('select').onclick = () => safe(async () => reportImport(await window.lakes.select()));
byId('select-folder').onclick = () => safe(async () => reportImport(await window.lakes.selectDirectories()));
byId('original').onchange = () => byId('image-stack').classList.toggle('show-original', byId('original').checked);
const viewport = byId('viewport');
function fitPreview() {
  zoom = 1;
  offset = { x: 0, y: 0 };
  byId('zoom-label').textContent = '适合窗口';
  sizePreview();
}
function zoomAt(factor, x = 0, y = 0) {
  if (byId('image-stack').hidden || !byId('preview').naturalWidth) return;
  const next = Math.min(16, Math.max(0.25, zoom * factor));
  const ratio = next / zoom;
  offset = { x: x + (offset.x - x) * ratio, y: y + (offset.y - y) * ratio };
  zoom = next;
  byId('zoom-label').textContent = `${Math.round(zoom * 100)}%`;
  sizePreview();
}
byId('fit').onclick = fitPreview;
byId('zoom-in').onclick = () => zoomAt(1.25);
byId('zoom-out').onclick = () => zoomAt(0.8);
viewport.addEventListener('wheel', event => {
  if (byId('image-stack').hidden) return;
  event.preventDefault();
  const rect = viewport.getBoundingClientRect();
  const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? rect.height : 1);
  zoomAt(Math.exp(-Math.max(-200, Math.min(200, delta)) * 0.003),
    event.clientX - rect.left - rect.width / 2, event.clientY - rect.top - rect.height / 2);
}, { passive: false });
let pan;
viewport.addEventListener('pointerdown', event => {
  if (event.button !== 0 || event.target.closest('button') || byId('image-stack').hidden) return;
  viewport.focus({ preventScroll: true });
  viewport.setPointerCapture(event.pointerId);
  pan = { id: event.pointerId, x: event.clientX, y: event.clientY, offset };
  viewport.classList.add('panning');
});
viewport.addEventListener('pointermove', event => {
  if (pan?.id !== event.pointerId) return;
  offset = { x: pan.offset.x + event.clientX - pan.x, y: pan.offset.y + event.clientY - pan.y };
  sizePreview();
});
viewport.addEventListener('lostpointercapture', () => {
  pan = undefined;
  viewport.classList.remove('panning');
});
viewport.addEventListener('keydown', event => {
  if (event.key === '+' || event.key === '=') zoomAt(1.25);
  else if (event.key === '-') zoomAt(0.8);
  else if (event.key === '0') fitPreview();
  else return;
  event.preventDefault();
});
byId('select-all').onchange = () => { checkedJobs.clear(); if (byId('select-all').checked) jobs.forEach(job => checkedJobs.add(job.id)); render(); };
byId('bulk-remove').onclick = () => safe(async () => { await window.lakes.removeMany([...checkedJobs]); checkedJobs.clear(); });
async function exportBatch(ids, format) {
  const result = await window.lakes.exportMany(ids, format);
  if (!result) return;
  failedExports = { ids: result.failed.map(failure => failure.id), format };
  byId('retry-export').hidden = !failedExports.ids.length;
  byId('notice').textContent = [
    `已保存 ${result.saved.length} 项，失败 ${result.failed.length} 项`,
    ...result.saved,
    ...result.failed.map(failure => `${failure.name} · ${failure.message}`),
  ].join('\n');
}
for (const format of ['png', 'zip']) {
  byId('bulk-' + format).onclick = () => safe(() => exportBatch([...checkedJobs], format));
}
byId('retry-export').onclick = () => safe(() => exportBatch(failedExports.ids, failedExports.format));
function showRerunResult({ completed, failed, cancelled }) {
  const summary = '重新生成完成 ' + completed + ' 张，失败 ' + failed.length + ' 张，取消 ' + cancelled + ' 张。';
  byId('notice').textContent = [summary, ...failed.map(item => item.name + ' · ' + item.message)].join('\n');
}
byId('rerun').onclick = () => safe(async () => {
  showRerunResult(await window.lakes.rerun(selected));
});
byId('bulk-rerun').onclick = () => safe(async () => {
  showRerunResult(await window.lakes.rerunMany([...checkedJobs]));
});
byId('apply-threshold').onclick = () => safe(async () => {
  const id = selected;
  const updated = await window.lakes.rethreshold(id, byId('result-threshold').value);
  if (updated && selected === id) showResultThreshold(updated.threshold);
  byId('notice').textContent = updated ? `当前结果阈值已更新为 ${updated.threshold.toFixed(2)}` : '已取消，保留原结果';
});
byId('preview').addEventListener('load', sizePreview);
byId('base-preview').addEventListener('load', sizePreview);
new ResizeObserver(sizePreview).observe(byId('viewport'));
window.addEventListener('keydown', event => {
  if (event.key !== 'Control' || event.repeat) return;
  byId('original').checked = true;
  byId('image-stack').classList.add('show-original');
});
window.addEventListener('keyup', event => {
  if (event.key !== 'Control') return;
  byId('original').checked = false;
  byId('image-stack').classList.remove('show-original');
});
window.addEventListener('blur', () => {
  byId('original').checked = false;
  byId('image-stack').classList.remove('show-original');
});
let dragDepth = 0;
window.addEventListener('dragenter', event => { event.preventDefault(); dragDepth++; byId('viewport').classList.add('dragging'); byId('drop-hint').hidden = false; });
window.addEventListener('dragover', event => { event.preventDefault(); if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy'; });
window.addEventListener('dragleave', event => {
  event.preventDefault(); dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) { byId('drop-hint').hidden = true; byId('viewport').classList.remove('dragging'); }
});
window.addEventListener('drop', event => {
  event.preventDefault(); dragDepth = 0; byId('drop-hint').hidden = true; byId('viewport').classList.remove('dragging');
  try {
    const paths = window.lakes.getDroppedPaths([...(event.dataTransfer?.files || [])]).filter(Boolean);
    if (!paths.length) throw new Error('没有读到拖入文件路径，请从 Finder 拖入影像或文件夹。');
    void safe(async () => reportImport(await window.lakes.enqueue(paths)));
  } catch (error) { byId('notice').textContent = error.message; }
});
for (const format of ['png', 'zip']) byId(format).onclick = () => safe(async () => {
  if (await window.lakes.save(selected, format)) byId('notice').textContent = '已保存';
});

function showView(album) {
  albumVisible = album;
  byId('single-panel').hidden = album;
  byId('album-panel').hidden = !album;
  byId('single-view').setAttribute('aria-pressed', String(!album));
  byId('album-view').setAttribute('aria-pressed', String(album));
  if (album) {
    request++;
    rendered = '';
    for (const id of ['base-preview', 'preview']) byId(id).removeAttribute('src');
    if (jobs.some(job => job.id === selected && ['done', 'updating'].includes(job.status))) {
      lastViewedImage = selected;
    }
    const index = albumJobs().findIndex(job => job.id === lastViewedImage);
    if (index >= 0) albumPage = Math.floor(index / Number(byId('album-size').value));
    renderAlbum();
    albumGrid.querySelector('.album-card.is-last-viewed')?.scrollIntoView({ block: 'nearest' });
  }
  else {
    albumGrid.replaceChildren();
    render();
    sizePreview();
  }
}

function albumJobs() {
  const onlyChecked = byId('album-filter').value === 'checked';
  return jobs.filter(job => ['done', 'updating'].includes(job.status) && (!onlyChecked || checkedJobs.has(job.id)));
}

function renderAlbum() {
  const size = Number(byId('album-size').value);
  const ready = albumJobs();
  const pages = Math.ceil(ready.length / size);
  albumPage = Math.min(albumPage, Math.max(0, pages - 1));
  byId('album-count').textContent = pages ? `第 ${albumPage + 1} / ${pages} 页 · 共 ${ready.length} 张` : '暂无已完成影像';
  byId('album-prev').disabled = albumPage === 0;
  byId('album-next').disabled = albumPage + 1 >= pages;
  const original = byId('album-original').checked || albumPeek;
  const previous = new Map([...albumGrid.children].map(card => [card.dataset.key, card]));
  const cards = ready.slice(albumPage * size, (albumPage + 1) * size).map(job => {
    const lastViewed = job.id === lastViewedImage;
    const key = [job.id, job.previewRevision, original, lastViewed, original ? 1 : job.minPixels].join(':');
    if (previous.has(key)) return previous.get(key);
    const card = document.createElement('button');
    card.className = 'album-card';
    card.classList.toggle('is-last-viewed', lastViewed);
    card.dataset.key = key;
    const preview = document.createElement('img');
    preview.loading = 'lazy';
    preview.decoding = 'async';
    preview.alt = original ? '原图' : '水体预测叠加';
    const title = document.createElement('strong');
    title.textContent = job.name;
    const meta = document.createElement('span');
    meta.textContent = `${(job.area / 1e6).toLocaleString('zh-CN', { maximumFractionDigits: 4 })} km² · 阈值 ${Number(job.threshold).toFixed(2)}`;
    preview.addEventListener('error', () => { preview.alt = '预览加载失败'; }, { once: true });
    card.append(preview, title, meta);
    if (lastViewed) {
      const badge = document.createElement('span');
      badge.className = 'last-viewed-label';
      badge.textContent = '刚查看';
      title.append(' ', badge);
    }
    card.onclick = () => { selected = job.id; showView(false); };
    window.lakes.preview(job.id, original).then(src => {
      if (src && card.isConnected) preview.src = src;
    }).catch(() => { if (card.isConnected) preview.alt = '预览加载失败'; });
    return card;
  });
  if (cards.length !== albumGrid.children.length || cards.some((card, i) => card !== albumGrid.children[i])) {
    albumGrid.replaceChildren(...cards);
  }
}

let albumPeek = false;
byId('single-view').onclick = () => showView(false);
byId('album-view').onclick = () => showView(true);
for (const id of ['album-size', 'album-filter']) {
  byId(id).onchange = () => { albumPage = 0; renderAlbum(); };
}
byId('album-original').onchange = renderAlbum;
byId('album-prev').onclick = () => { albumPage--; renderAlbum(); };
byId('album-next').onclick = () => { albumPage++; renderAlbum(); };
function peekAlbum(peek) {
  if (albumPeek === peek) return;
  albumPeek = peek;
  if (albumVisible) renderAlbum();
}
window.addEventListener('keydown', event => { if (event.key === 'Control') peekAlbum(true); });
window.addEventListener('keyup', event => { if (event.key === 'Control') peekAlbum(false); });
window.addEventListener('blur', () => peekAlbum(false));
