const { app, BrowserWindow, dialog, ipcMain, net, protocol } = require('electron');
const { spawn } = require('node:child_process');
const { createInterface } = require('node:readline');
const { copyFile, mkdir, readFile, rename, rm, writeFile } = require('node:fs/promises');
const { readdir, stat } = require('node:fs/promises');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
protocol.registerSchemesAsPrivileged([{ scheme: 'lakes-preview', privileges: { standard: true, secure: true, stream: true } }]);
const { constants, existsSync } = require('node:fs');
const { randomUUID } = require('node:crypto');
const { createDeviceSettings } = require('./device-settings.cjs');
const { prepareTrialTerrain } = require('./trial-data.cjs');

const root = app.isPackaged ? process.resourcesPath : path.resolve(__dirname, '..');
const workerRoot = app.isPackaged ? path.join(root, 'workers') : __dirname;
const python = process.env.LAKES_PYTHON || (app.isPackaged
  ? path.join(root, 'runtime', process.platform === 'win32' ? 'python.exe' : 'bin/python')
  : path.join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python'));
const weights = process.env.LAKES_WEIGHTS || (app.isPackaged ? path.join(root, 'trial-data', 'models', 'GE_97.81.pt') : path.join(root,
  'outputs/guizhou_E_aspp_teacher0985_x399_global_control/rgb_nir_slope/runs/seed_42/D_teacher_dense/best.pt'));
const jobs = [];
let window;
let active;
let closing = false;
const children = new Set();

function trackChild(child) {
  children.add(child);
  child.once('close', () => children.delete(child));
  return child;
}
let session;
let selectedWeights = weights;
const deliveryModelName = 'GE_97.81';
const bundledModelNames = ['GC_98.62', 'GE_97.81'];
const preferredModel = 'guizhou_E_teacher0985_IoU97.81/best.pt';
const modelLabel = file => path.basename(file) === 'best.pt' && path.basename(path.dirname(file)).startsWith('guizhou_E_teacher')
  ? path.basename(path.dirname(file)) : path.basename(file);
let selectedModelName = process.env.LAKES_WEIGHTS ? modelLabel(weights) : deliveryModelName;
let selectedThreshold = 0.8;
let globalMinPixels = 100;
let filterQueue = Promise.resolve();
const pendingFilters = new Map();
const effectiveMinPixels = job => job.minPixelsOverride ?? globalMinPixels;
let directories = {};
const trialData = path.join(root, 'trial-data');
const trialDirectory = (name, fallback) => {
  const directory = path.join(trialData, name);
  return existsSync(directory) ? directory : fallback;
};
const directoryKinds = {
  model: () => existsSync(path.join(trialData, 'best.pt')) ? trialData : trialDirectory('models', path.dirname(weights)),
  imagery: () => trialDirectory('imagery', app.getPath('documents')),
  downloads: () => app.getPath('downloads'),
  dem: () => process.env.LAKES_TERRAIN_DIR || (app.isPackaged
    ? path.join(app.getPath('userData'), 'terrain') : trialDirectory('terrain', path.join(root, 'data', 'terrain'))),
};
const directorySettingsPath = () => path.join(app.getPath('userData'), 'directory-settings.json');
const defaultDirectory = kind => directories[kind] || directoryKinds[kind]();
const deviceSettings = createDeviceSettings({
  filename: () => path.join(app.getPath('userData'), 'inference-settings.json'),
  probe: () => new Promise((resolve, reject) => {
    if (closing) return reject(new Error('应用正在退出'));
    const child = trackChild(spawn(python, [path.join(workerRoot, 'inspect_devices.py')], {
      cwd: root, windowsHide: true,
      env: { ...process.env, PYTHONPATH: path.join(root, 'src'), PYTHONUTF8: '1', PYTHONDONTWRITEBYTECODE: '1' },
    }));
    let output = '', errors = '';
    const timeout = setTimeout(() => {
      child.kill();
      reject(new Error('设备检测超时，请重试并检查 Python 环境'));
    }, 60000);
    child.stdout.on('data', data => { output = (output + data).slice(-16384); });
    child.stderr.on('data', data => { errors = (errors + data).slice(-4096); });
    child.once('error', error => { clearTimeout(timeout); reject(error); });
    child.once('close', code => {
      clearTimeout(timeout);
      if (code !== 0) return reject(new Error(errors.trim() || '无法检测推理设备，请检查 Python 依赖'));
      try { resolve(JSON.parse(output.trim())); } catch { reject(new Error('设备检测返回了无效结果')); }
    });
  }),
});

function publish() {
  if (window && !window.isDestroyed()) {
    window.webContents.send('jobs', jobs.map(job => {
      const { id, image, status, message, area, stage, modelName, threshold, resumeStatus, device,
        actualDevice, deviceName, minPixelsOverride } = job;
      return { id, image, name: path.basename(image), status, message, area, stage, modelName,
        threshold, resumeStatus, device, actualDevice, deviceName, minPixelsOverride,
        minPixels: effectiveMinPixels(job), previewRevision: job.resultFolder && path.basename(job.resultFolder) };
    }));
  }
}

function spawnWorker(script, args, terrain) {
  if (closing) throw new Error('应用正在退出');
  return trackChild(spawn(python, [path.join(workerRoot, script), ...args], {
    cwd: root,
    windowsHide: true,
    env: {
      ...process.env, PYTHONPATH: path.join(root, 'src'), PYTHONUTF8: '1',
      PYTHONDONTWRITEBYTECODE: '1',
      LAKES_TERRAIN_DIR: terrain,
    },
  }));
}

function worker(script, args, onProgress = () => {}, owner = active) {
  const child = spawnWorker(script, args, defaultDirectory('dem'));
  if (owner) owner.child = child;
  let error = '';
  let workerError;
  const lines = createInterface({ input: child.stdout });
  lines.on('line', line => {
    try {
      const event = JSON.parse(line);
      if (event.stage === 'error') workerError = event.message;
      onProgress(event);
    } catch { /* Worker logs are separate from progress. */ }
  });
  child.stderr.on('data', chunk => { error = (error + chunk.toString()).slice(-4096); });
  return new Promise((resolve, reject) => {
    child.once('error', reject);
    child.once('close', code => code === 0 ? resolve() : reject(new Error(workerError || error.trim() || '任务已停止')));
  });
}

const residentProcesses = new Map();

function stopResidentWorker(state) {
  if (state.stopping) return;
  state.stopping = true;
  clearTimeout(state.idle);
  state.child.kill();
}

async function residentWorker(script, args, key, onProgress = () => {}) {
  let state = residentProcesses.get(script);
  if (state && (state.stopping || state.key !== key)) {
    stopResidentWorker(state);
    await state.closed;
    state = undefined;
  }
  if (active.cancelled) return;

  if (!state) {
    const child = spawnWorker(script, ['--serve'], defaultDirectory('dem'));
    state = { child, key, jobs: 0, stderr: '' };
    residentProcesses.set(script, state);
    state.closed = new Promise(resolve => {
      child.once('close', () => {
        if (residentProcesses.get(script) === state) residentProcesses.delete(script);
        clearTimeout(state.idle);
        state.request?.reject(new Error(state.request.error || state.stderr.trim() || '任务进程已停止'));
        state.request = undefined;
        resolve();
      });
    });
    child.on('error', error => { state.stderr = error.message; });
    child.stdin.on('error', error => {
      state.stderr = error.message;
      stopResidentWorker(state);
    });
    child.stderr.on('data', chunk => { state.stderr = (state.stderr + chunk.toString()).slice(-4096); });
    const lines = createInterface({ input: child.stdout });
    lines.on('line', line => {
      let event;
      try { event = JSON.parse(line); } catch { return; }
      const request = state.request;
      if (!request) return;
      if (event.worker_complete === true) {
        if (!event.ok) return; // Python exits. Wait for close before starting another task.
        state.request = undefined;
        request.peakRSS = Math.max(request.peakRSS, event.peak_rss_bytes ?? 0);
        state.jobs++;
        // Large results are allowed to finish, then their worker is released
        // before the preview process allocates its own buffers.
        const inference = script === 'run_inference.py';
        if (state.jobs >= (inference ? 12 : 32) ||
            request.peakRSS >= (inference ? 1024 : 512) * 1024 ** 2 ||
            request.imagePixels >= 8_000_000) {
          stopResidentWorker(state);
          void state.closed.then(request.resolve);
        } else {
          state.idle = setTimeout(() => stopResidentWorker(state), 30_000);
          state.idle.unref();
          request.resolve();
        }
        return;
      }
      if (event.stage === 'error') request.error = event.message;
      if (event.stage === 'done') request.imagePixels = event.image_pixels;
      if (event.metrics?.peak_rss_bytes) request.peakRSS = Math.max(request.peakRSS, event.metrics.peak_rss_bytes);
      request.onProgress(event);
    });
  }

  clearTimeout(state.idle);
  state.stderr = '';
  active.child = state.child;
  await new Promise((resolve, reject) => {
    state.request = { resolve, reject, onProgress, peakRSS: 0 };
    state.child.stdin.write(JSON.stringify(args) + '\n');
  });
  active.child = undefined;
}

function runInference(image, weights, threshold, output, device, onProgress) {
  return residentWorker('run_inference.py', ['--image', image, '--weights', weights,
    '--threshold', String(threshold), '--output', output, '--device', device],
    JSON.stringify([defaultDirectory('dem'), device]), onProgress);
}

async function drain() {
  if (active || closing) return;
  const job = jobs.find(item => item.status === 'queued');
  if (!job) return;
  active = { id: job.id, cancelled: false };
  job.status = 'running';
  publish();
  try {
    await rm(job.folder, { recursive: true, force: true });
    await mkdir(job.folder, { recursive: true });
    job.resultFolder = job.folder;
    if (active.cancelled) return;
    job.stage = '准备输入';
    publish();
    await runInference(job.image, job.weights, job.threshold, job.folder, job.device, event => {
      if (event.stage === 'device') { job.actualDevice = event.device; job.deviceName = event.device_name; }
      if (event.stage) job.stage = event.message || event.stage;
      if (event.message) job.message = event.message;
      if (event.stage === 'done') job.area = event.area_m2;
      publish();
    });
    if (active.cancelled) return;
    job.stage = '正在生成预览';
    job.message = '';
    publish();
    await prepareResultPreview(job, job.folder);
    job.status = 'done';
    job.stage = '已完成';
  } catch (error) {
    job.status = 'failed';
    job.message = error.message;
  } finally {
    if (active.cancelled) {
      job.status = 'cancelled';
      job.stage = '';
      job.message = '';
    }
    active = undefined;
    publish();
    void drain();
  }
}

function authorized(event) {
  if (!window || event.sender !== window.webContents) throw new Error('无效的窗口');
}

async function enqueueImages(event, filePaths, hold = false) {
  authorized(event);
  const accepted = [];
  const rejected = [];
  const alreadyAdded = new Set(jobs.map(job => path.resolve(job.image)));
  const duplicates = [];
  for (const value of filePaths) {
    const image = path.resolve(value);
    const extension = path.extname(image).toLowerCase();
    if (!['.tif', '.tiff', '.img'].includes(extension)) {
      rejected.push(path.basename(image) + '：仅支持 .img、.tif、.tiff');
      continue;
    }
    if (extension === '.img') {
      try {
        const headers = (await readdir(path.dirname(image))).filter(name =>
          path.parse(name).name.toLowerCase() === path.parse(image).name.toLowerCase()
          && path.extname(name).toLowerCase() === '.hdr');
        if (!headers.length) throw new Error('HDR not found');
      } catch {
        rejected.push(path.basename(image) + '：缺少同名 .hdr 文件');
        continue;
      }
    }
    if (alreadyAdded.has(image)) {
      duplicates.push(path.basename(image));
      continue;
    }
    alreadyAdded.add(image);
    accepted.push(image);
  }
  for (const image of accepted) {
    const id = randomUUID();
    jobs.push({ id, image, weights: selectedWeights, modelName: selectedModelName,
      threshold: selectedThreshold, device: deviceSettings.selected, folder: path.join(session, id), status: hold ? 'pending' : 'queued', stage: hold ? '待开始' : '等待推理' });
  }
  publish();
  void drain();
  return { rejected, duplicates, added: accepted.length };
}

async function scanDirectory(folder, recursive, imageFiles, seen) {
  const entries = await readdir(folder, { withFileTypes: true });
  for (const entry of entries) {
    const target = path.join(folder, entry.name);
    if (entry.isDirectory() && recursive) await scanDirectory(target, recursive, imageFiles, seen);
    else if (entry.isFile() && ['.img', '.tif', '.tiff'].includes(path.extname(entry.name).toLowerCase())) {
      const resolved = path.resolve(target);
      if (!seen.has(resolved)) {
        seen.add(resolved);
        imageFiles.push(resolved);
      }
    }
  }
}

async function importDirectories(event, folders, recursive) {
  authorized(event);
  const seen = new Set();
  const imageFiles = [];
  let hold = false;
  for (const folder of folders) {
    const details = await stat(folder);
    if (details.isDirectory()) {
      hold = true;
      await scanDirectory(folder, recursive, imageFiles, seen);
    }
    else imageFiles.push(folder);
  }
  const result = await enqueueImages(event, imageFiles, hold);
  return { ...result, scanned: imageFiles.length };
}

ipcMain.handle('select', async event => {
  authorized(event);
  const { filePaths } = await dialog.showOpenDialog(window, {
    properties: ['openFile', 'multiSelections'],
    defaultPath: defaultDirectory('imagery'),
    filters: [{ name: 'Lakes 五波段影像', extensions: ['tif', 'tiff', 'img'] }],
  });
  return enqueueImages(event, filePaths);
});
ipcMain.handle('select-directories', async event => {
  authorized(event);
  const { filePaths } = await dialog.showOpenDialog(window, {
    properties: ['openDirectory', 'multiSelections'],
    defaultPath: defaultDirectory('imagery'),
  });
  if (!filePaths.length) return null;
  const choice = await dialog.showMessageBox(window, {
    type: 'question', buttons: ['包含子文件夹', '仅当前文件夹', '取消'], defaultId: 0, cancelId: 2,
    message: '扫描所选文件夹中的影像',
  });
  if (choice.response === 2) return null;
  return importDirectories(event, filePaths, choice.response === 0);
});
ipcMain.handle('enqueue-dropped', (event, entries) => {
  if (!Array.isArray(entries)) throw new Error('无效的拖入文件列表');
  return importDirectories(event, entries, true);
});
ipcMain.handle('get-model', event => {
  authorized(event);
  return { name: selectedModelName, path: selectedWeights, threshold: selectedThreshold };
});
ipcMain.handle('set-threshold', (event, value) => {
  authorized(event);
  const threshold = Number(value);
  if (!Number.isFinite(threshold) || threshold <= 0 || threshold >= 1) throw new Error('阈值必须介于 0 和 1 之间');
  selectedThreshold = threshold;
  return threshold;
});
ipcMain.handle('get-directories', event => {
  authorized(event);
  return Object.fromEntries(Object.keys(directoryKinds).map(kind => [kind, defaultDirectory(kind)]));
});
ipcMain.handle('get-devices', (event, refresh) => {
  authorized(event);
  return deviceSettings.get(refresh === true);
});
ipcMain.handle('set-device', async (event, device) => {
  authorized(event);
  const report = await deviceSettings.set(device);
  if (!closing && window && !window.isDestroyed()) window.webContents.send('device', report);
  return report;
});
ipcMain.handle('choose-directory', async (event, kind) => {
  authorized(event);
  if (!Object.hasOwn(directoryKinds, kind)) throw new Error('目录类型无效');
  const { filePaths } = await dialog.showOpenDialog(window, {
    defaultPath: defaultDirectory(kind), properties: ['openDirectory'],
  });
  if (!filePaths.length) return null;
  const next = { ...directories, [kind]: filePaths[0] };
  const target = directorySettingsPath();
  const temporary = target + '.' + randomUUID();
  await mkdir(path.dirname(target), { recursive: true });
  try {
    await writeFile(temporary, JSON.stringify(next));
    await rename(temporary, target);
    directories = next;
  } finally {
    await rm(temporary, { force: true });
  }
  return filePaths[0];
});
async function listModels() {
  const folder = defaultDirectory('model');
  const models = [];
  async function scan(dir, depth) {
    const entries = await readdir(dir, { withFileTypes: true }).catch(error => {
      if (error.code === 'ENOENT') return [];
      throw error;
    });
    for (const entry of entries) {
      const file = path.join(dir, entry.name);
      if (entry.isDirectory() && depth > 0 && !entry.name.startsWith('.')) await scan(file, depth - 1);
      if (entry.isFile() && /\.(pt|pth)$/i.test(entry.name)) {
        models.push({ path: file, name: path.relative(folder, file) });
      }
    }
  }
  await scan(folder, 3);
  for (const name of bundledModelNames) {
    const file = path.join(trialData, 'models', name + '.pt');
    if (!existsSync(file)) continue;
    const existing = models.find(model => model.path === file);
    if (existing) existing.name = name;
    else models.push({ path: file, name });
  }
  return models.sort((a, b) => a.name.localeCompare(b.name));
}
ipcMain.handle('list-models', async event => {
  authorized(event);
  return { current: selectedWeights, models: await listModels() };
});
ipcMain.handle('select-model', async (event, candidate) => {
  authorized(event);
  if (!(await listModels()).some(model => model.path === candidate)) throw new Error('该权重不在模型列表中');
  return selectModel(candidate);
});
ipcMain.handle('choose-model', async event => {
  authorized(event);
  const { filePaths } = await dialog.showOpenDialog(window, {
    properties: ['openFile'],
    defaultPath: defaultDirectory('model'),
    filters: [{ name: 'PyTorch 模型权重', extensions: ['pt', 'pth'] }],
  });
  if (!filePaths.length) return null;
  return selectModel(path.resolve(filePaths[0]));
});
async function selectModel(candidate) {
  let metadata;
  const inspection = trackChild(spawn(python, [path.join(workerRoot, 'inspect_model.py'), candidate], {
    cwd: root, windowsHide: true,
    env: { ...process.env, PYTHONPATH: path.join(root, 'src'), PYTHONDONTWRITEBYTECODE: '1' },
  }));
  const lines = createInterface({ input: inspection.stdout });
  lines.on('line', line => { try { metadata = JSON.parse(line); } catch { /* Ignore progress text. */ } });
  const errors = [];
  inspection.stderr.on('data', chunk => errors.push(chunk.toString()));
  const code = await new Promise((resolve, reject) => {
    inspection.once('error', reject);
    inspection.once('close', resolve);
  });
  if (code !== 0 || !metadata) throw new Error(errors.join('').trim() || '模型格式或配置不受支持');
  selectedWeights = candidate;
  const bundledName = bundledModelNames.find(name => candidate === path.join(trialData, 'models', name + '.pt'));
  const isDefaultModel = candidate.endsWith(path.sep + path.normalize(preferredModel)) ||
    (!process.env.LAKES_WEIGHTS && candidate === weights);
  selectedModelName = bundledName ?? (isDefaultModel ? deliveryModelName : metadata.name);
  const model = { ...metadata, name: selectedModelName, path: candidate, threshold: selectedThreshold };
  window.webContents.send('model', model);
  return model;
}
ipcMain.handle('retry', (event, id, device) => {
  authorized(event);
  if (device !== undefined && device !== 'cpu') throw new Error('重试设备只能显式指定 CPU');
  const job = jobs.find(item => item.id === id && ['failed', 'cancelled'].includes(item.status));
  if (!job) return;
  if (active?.id === id) throw new Error('请等待当前任务停止后再重试');
  if (device === 'cpu') job.device = 'cpu';
  delete job.actualDevice;
  delete job.deviceName;
  delete job.resumeStatus;
  job.status = 'queued';
  job.message = '';
  job.stage = '等待推理';
  publish();
  void drain();
});
ipcMain.handle('remove', async (event, id) => {
  authorized(event);
  const index = jobs.findIndex(item => item.id === id && active?.id !== id);
  if (index < 0) return false;
  const [job] = jobs.splice(index, 1);
  await rm(job.folder, { recursive: true, force: true });
  publish();
  return true;
});
ipcMain.handle('remove-many', async (event, ids) => {
  authorized(event);
  const removable = jobs.filter(job => ids.includes(job.id) && active?.id !== job.id);
  let removed = 0;
  for (const job of removable) {
    const index = jobs.indexOf(job);
    if (index < 0 || active?.id === job.id) continue;
    jobs.splice(index, 1);
    removed++;
    await rm(job.folder, { recursive: true, force: true });
  }
  publish();
  return removed;
});
ipcMain.handle('rethreshold', async (event, id, threshold) => {
  authorized(event);
  if (active) throw new Error('当前有任务运行，请等待队列空闲后再调整阈值');
  const job = jobs.find(item => item.id === id && item.status === 'done');
  if (!job) throw new Error('请选择已完成的影像');
  active = { id, cancelled: false };
  try {
    return await updateResult(job, Number(threshold));
  } finally {
    active = undefined;
    publish();
    void drain();
  }
});

ipcMain.handle('rerun', (event, id) => rerunResults(event, [id]));
ipcMain.handle('rerun-many', (event, ids) => rerunResults(event, ids));

async function rerunResults(event, ids) {
  authorized(event);
  if (closing || active) throw new Error('当前有任务运行，请等待队列空闲后再重新生成');
  const selected = new Set(ids);
  const batch = jobs.filter(job => selected.has(job.id) && job.status === 'done');
  if (!batch.length) throw new Error('请选择已完成的影像');
  const inference = { weights: selectedWeights, modelName: selectedModelName, device: deviceSettings.selected };
  const result = { completed: 0, failed: [], cancelled: 0 };
  active = { id: batch[0].id, cancelled: false };
  try {
    for (const job of batch) {
      if (active.cancelled || closing) break;
      if (!jobs.includes(job)) continue;
      active.id = job.id;
      active.child = undefined;
      try {
        if (await updateResult(job, job.threshold, inference)) result.completed++;
      } catch (error) {
        result.failed.push({ name: path.basename(job.image), message: error.message });
      }
    }
    result.cancelled = batch.length - result.completed - result.failed.length;
    return result;
  } finally {
    active = undefined;
    publish();
    void drain();
  }
}

async function updateResult(job, threshold, newModel) {
  const rerun = Boolean(newModel);
  if (!Number.isFinite(threshold) || threshold <= 0 || threshold >= 1) throw new Error('阈值必须介于 0 和 1 之间');
  const previous = job.resultFolder;
  const staging = path.join(job.folder, randomUUID());
  let area = job.area;
  const inference = newModel ?? { weights: job.weights, device: job.actualDevice || job.device };
  const actual = {};
  job.status = 'updating';
  job.stage = rerun ? '正在重新生成' : '按新阈值重新生成';
  job.message = '';
  publish();
  try {
    await mkdir(staging);
    const probability = job.probability || path.join(previous, 'probability.npy');
    if (active.cancelled) return false;
    if (!rerun && await stat(probability).then(() => true, error => {
      if (error.code === 'ENOENT') return false;
      throw error;
    })) {
      await copyFile(path.join(previous, 'mask.tif'), path.join(staging, 'mask.tif'));
      if (active.cancelled) return false;
      await worker('rethreshold.py', ['--folder', staging, '--probability', probability, '--threshold', String(threshold)], event => {
        if (event.stage === 'done') area = event.area_m2;
      });
    } else {
      if (active.cancelled) return false;
      await runInference(job.image, inference.weights, threshold, staging, inference.device, event => {
        if (event.stage === 'device') {
          actual.actualDevice = event.device;
          actual.deviceName = event.device_name;
        }
        if (event.stage === 'done') area = event.area_m2;
        if (rerun && event.message && event.stage !== 'error') {
          job.stage = event.message;
          publish();
        }
      });
    }
    if (active.cancelled) return false;
    await prepareResultPreview(job, staging);
    if (active.cancelled) return false;
    const hasProbability = await stat(path.join(staging, 'probability.npy')).then(() => true, error => {
      if (error.code === 'ENOENT') return false;
      throw error;
    });
    if (active.cancelled) return false;
    if (rerun && !hasProbability) throw new Error('重新生成结果时缺少概率文件');
    if (hasProbability) {
      job.probability = path.join(staging, 'probability.npy');
    } else if (previous === job.folder) {
      // The first result also owns the probability array shared by later revisions.
      job.probability = probability;
    }
    if (rerun) Object.assign(job, inference, actual);
    job.resultFolder = staging;
    job.threshold = threshold;
    job.area = area;
    return { threshold: job.threshold };
  } catch (error) {
    if (active.cancelled) return false;
    throw error;
  } finally {
    job.status = 'done'; job.stage = '已完成';
    if (job.resultFolder !== staging) await rm(staging, { recursive: true, force: true }).catch(console.error);
    else if (previous !== job.folder && !job.probability?.startsWith(previous + path.sep)) {
      await rm(previous, { recursive: true, force: true }).catch(console.error);
    }
    publish();
  }
}
const exportFiles = { png: 'export-preview.png', zip: 'water.zip' };

async function exportSource(job, format) {
  if (format === 'zip') await worker('export_result.py', ['shapefile', job.resultFolder]);
  const source = path.join(job.resultFolder, exportFiles[format]);
  if (format === 'png' && !existsSync(source)) {
    await worker('export_result.py', ['png', job.resultFolder, '--image', job.image, '--limit', '2048']);
  }
  return source;
}

ipcMain.handle('export-many', async (event, ids, format) => {
  authorized(event);
  if (!Object.hasOwn(exportFiles, format)) throw new Error('不支持的导出格式');
  const { filePaths } = await dialog.showOpenDialog(window, { defaultPath: defaultDirectory('downloads'), properties: ['openDirectory', 'createDirectory'] });
  if (!filePaths.length) return null;
  if (active) throw new Error('请等当前任务完成后再批量导出');
  const results = { saved: [], failed: [] };
  active = { id: null };
  try {
    for (const job of jobs.filter(job => ids.includes(job.id) && job.status === 'done')) {
      active.id = job.id;
      try {
        const source = await exportSource(job, format);
        const stem = `${path.parse(job.image).name}_water_${job.threshold}`;
        for (let index = 1; ; index++) {
          const name = `${stem}${index === 1 ? '' : '_' + index}.${format}`;
          try {
            await copyFile(source, path.join(filePaths[0], name), constants.COPYFILE_EXCL);
            results.saved.push(name);
            break;
          } catch (error) {
            if (error.code !== 'EEXIST') throw error;
          }
        }
      } catch (error) {
        results.failed.push({ id: job.id, name: job.image, message: error.message });
      }
    }
  } finally {
    active = undefined; void drain();
  }
  return results;
});
ipcMain.handle('start-pending', event => {
  authorized(event);
  const pending = jobs.filter(job => job.status === 'pending');
  for (const job of pending) {
    Object.assign(job, { weights: selectedWeights, modelName: selectedModelName,
      threshold: selectedThreshold, device: deviceSettings.selected, status: 'queued', stage: '等待推理' });
  }
  publish();
  void drain();
  return pending.length;
});
ipcMain.handle('cancel-all', event => {
  authorized(event);
  for (const job of jobs) {
    if (['queued', 'pending'].includes(job.status)) {
      job.resumeStatus = job.status;
      job.status = 'cancelled';
      job.stage = '';
    }
  }
  const running = jobs.find(job => job.id === active?.id && ['running', 'updating'].includes(job.status));
  if (running) {
    if (running.status === 'running') running.resumeStatus = 'queued';
    active.cancelled = true;
    active.child?.kill();
  }
  publish();
});
ipcMain.handle('resume-all', event => {
  authorized(event);
  const restored = { queued: 0, pending: 0 };
  for (const job of jobs) {
    if (job.status !== 'cancelled' || !job.resumeStatus) continue;
    job.status = job.resumeStatus;
    job.stage = job.status === 'pending' ? '待开始' : '等待推理';
    job.message = '';
    restored[job.status]++;
    delete job.resumeStatus;
  }
  publish();
  void drain();
  return restored;
});
ipcMain.handle('cancel', (event, id) => {
  authorized(event);
  const job = jobs.find(item => item.id === id);
  if (['queued', 'pending'].includes(job?.status)) {
    job.status = 'cancelled';
    job.stage = '';
    publish();
  } else if (['running', 'updating'].includes(job?.status) && active?.id === id) {
    active.cancelled = true;
    active.child?.kill();
  }
});
const previewFiles = {
  base: 'base.png', prediction: 'preview.png',
  'thumbnail-base': 'thumbnail-base.png', 'thumbnail-prediction': 'thumbnail-prediction.png',
};

function previewJob(id) {
  return jobs.find(job => job.id === id && ['done', 'updating'].includes(job.status));
}

ipcMain.handle('set-min-pixels', (event, id, value) => {
  authorized(event);
  const minimum = value === null ? null : Number(value);
  if ((id === null || minimum !== null) && (!Number.isSafeInteger(minimum) || minimum < 1)) {
    throw new Error('最小面积请输入大于等于 1 的整数');
  }
  if (id === null) globalMinPixels = minimum;
  else {
    const job = previewJob(id);
    if (!job) throw new Error('请选择已完成的影像');
    job.minPixelsOverride = minimum;
  }
  publish();
  return minimum;
});

function currentPreview(job, folder, minimum) {
  return !closing && previewJob(job.id)?.resultFolder === folder && effectiveMinPixels(job) === minimum;
}

async function prepareResultPreview(job, folder) {
  const initialMinimum = effectiveMinPixels(job);
  await residentWorker('export_result.py', ['preview', folder, '--image', job.image, '--limit', '1536',
    '--min-pixels', String(initialMinimum)]);
  // A setting changed while the combined preview was running.
  for (let minimum = effectiveMinPixels(job);
    !active.cancelled && minimum !== initialMinimum;) {
    try {
      const marker = path.join(folder, 'display-' + minimum, 'thumbnail-prediction.png');
      if (!existsSync(marker)) await renderFilteredPreview(folder, minimum);
    } catch (error) {
      // Preserve the inference result. A preview request can retry the display filter.
      if (!active.cancelled) console.error('无法预生成掩膜显示预览', error);
    }
    const current = effectiveMinPixels(job);
    if (current === minimum) break;
    minimum = current;
  }
}

function renderFilteredPreview(folder, minimum) {
  return residentWorker('export_result.py', ['display', folder, '--min-pixels', String(minimum)]);
}

function filteredPreview(job, folder, minimum) {
  const destination = path.join(folder, 'display-' + minimum);
  if (existsSync(path.join(destination, 'thumbnail-prediction.png'))) return Promise.resolve(destination);
  if (!pendingFilters.has(destination)) {
    const task = filterQueue.then(async () => {
      while (active && currentPreview(job, folder, minimum)) {
        await new Promise(resolve => setTimeout(resolve, 100));
      }
      if (!currentPreview(job, folder, minimum)) return;
      active = { id: job.id };
      try {
        await renderFilteredPreview(folder, minimum);
      } finally {
        active = undefined;
        void drain();
      }
    }).finally(() => pendingFilters.delete(destination));
    filterQueue = task.catch(() => {});
    pendingFilters.set(destination, task);
  }
  return pendingFilters.get(destination).then(() => destination);
}

function previewURL(job, layer) {
  const url = new URL('lakes-preview://scene/' + job.id + '/' + path.basename(job.resultFolder) + '/' + layer);
  if (layer.endsWith('prediction')) url.searchParams.set('minimum', effectiveMinPixels(job));
  return url.href;
}

ipcMain.handle('preview', (event, id, original) => {
  authorized(event);
  const job = previewJob(id);
  return job ? previewURL(job, original === true ? 'thumbnail-base' : 'thumbnail-prediction') : null;
});
ipcMain.handle('preview-pair', (event, id) => {
  authorized(event);
  const job = previewJob(id);
  return job ? { base: previewURL(job, 'base'), prediction: previewURL(job, 'prediction') } : null;
});

ipcMain.handle('save', async (event, id, format) => {
  authorized(event);
  const job = jobs.find(item => item.id === id && item.status === 'done');
  if (!job || !Object.hasOwn(exportFiles, format)) return;
  const { filePath } = await dialog.showSaveDialog(window, {
    defaultPath: path.join(defaultDirectory('downloads'), path.parse(job.image).name + '_water.' + format),
    filters: [{ name: { zip: 'Shapefile ZIP', png: 'PNG' }[format], extensions: [format] }],
  });
  if (!filePath || closing || !jobs.includes(job)) return;
  if (active) throw new Error('请等当前任务完成后导出');
  active = { id };
  try {
    await copyFile(await exportSource(job, format), filePath);
  } finally {
    active = undefined; void drain();
  }
  return true;
});

app.whenReady().then(async () => {
  const icon = path.join(__dirname, 'assets', process.platform === 'win32' ? 'icon.ico' : 'icon.png');
  if (process.platform === 'darwin') app.dock?.setIcon(icon);
  await deviceSettings.load();
  try {
    const settings = JSON.parse(await readFile(directorySettingsPath(), 'utf8'));
    for (const kind of Object.keys(directoryKinds)) {
      if (typeof settings?.[kind] === 'string' && path.isAbsolute(settings[kind])) directories[kind] = settings[kind];
    }
  } catch (error) {
    if (error.code !== 'ENOENT') console.warn('无法读取默认目录设置', error);
  }
  if (app.isPackaged && !directories.dem && !process.env.LAKES_TERRAIN_DIR) {
    await prepareTrialTerrain(path.join(trialData, 'terrain'), defaultDirectory('dem'));
  }
  if (!process.env.LAKES_WEIGHTS && !app.isPackaged) {
    const preferred = path.join(defaultDirectory('model'), preferredModel);
    if (await stat(preferred).then(info => info.isFile(), () => false)) {
      selectedWeights = preferred;
      selectedModelName = deliveryModelName;
    } else if (existsSync(path.join(trialData, 'models', 'GE_97.81.pt'))) {
      selectedWeights = path.join(trialData, 'models', 'GE_97.81.pt');
      selectedModelName = deliveryModelName;
    } else if (existsSync(path.join(trialData, 'best.pt'))) {
      selectedWeights = path.join(trialData, 'best.pt');
      selectedModelName = deliveryModelName;
    }
  }
  session = path.join(app.getPath('temp'), 'lakes-desktop-' + randomUUID());
  await mkdir(session, { recursive: true });
  protocol.handle('lakes-preview', async request => {
    const url = new URL(request.url);
    const [, id, revision, layer, extra] = url.pathname.split('/');
    const job = previewJob(id);
    if (request.method !== 'GET' || url.host !== 'scene' || extra !== undefined ||
        !job || revision !== path.basename(job.resultFolder) || !Object.hasOwn(previewFiles, layer)) {
      return new Response(null, { status: 404 });
    }
    const revisionFolder = job.resultFolder;
    let folder = revisionFolder;
    if (layer.endsWith('prediction')) {
      const minimum = Number(url.searchParams.get('minimum') ?? 1);
      if (!currentPreview(job, revisionFolder, minimum)) return new Response(null, { status: 404 });
      try {
        folder = await filteredPreview(job, revisionFolder, minimum);
      } catch (error) {
        console.error('无法生成掩膜显示预览', error);
        return new Response(null, { status: 500 });
      }
      if (!currentPreview(job, revisionFolder, minimum) ||
          !existsSync(path.join(folder, previewFiles[layer]))) return new Response(null, { status: 404 });
    }
    return net.fetch(pathToFileURL(path.join(folder, previewFiles[layer])).href,
      { signal: request.signal });
  });
  window = new BrowserWindow({
    icon,
    title: 'Lakes 水体预测', width: 1160, height: 780, minWidth: 680, minHeight: 540,
    webPreferences: { preload: path.join(__dirname, 'preload.cjs'), contextIsolation: true, sandbox: true },
  });
  window.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  window.webContents.on('will-navigate', event => event.preventDefault());
  await window.loadFile(path.join(__dirname, 'index.html'));
}).catch(error => {
  dialog.showErrorBox('Lakes 启动失败', error.message);
  app.quit();
});
app.on('window-all-closed', () => app.quit());
app.on('before-quit', event => {
  if (closing || !session) return;
  event.preventDefault();
  closing = true;
  if (active) active.cancelled = true;
  const stopped = [...children].map(child => new Promise(resolve => {
    child.once('close', resolve);
    if (child.exitCode === null && child.signalCode === null) child.kill();
  }));
  void Promise.all(stopped)
    .then(() => rm(session, { recursive: true, force: true }))
    .catch(console.error)
    .finally(() => app.quit());
});
