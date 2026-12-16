const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const vm = require('node:vm');
const { createRequire } = require('node:module');
const { fileURLToPath } = require('node:url');
const { EventEmitter } = require('node:events');
const { PassThrough } = require('node:stream');

async function until(predicate) {
  const end = Date.now() + 5000;
  while (!predicate()) {
    if (Date.now() > end) throw new Error('Timed out waiting for task state');
    await new Promise(resolve => setTimeout(resolve, 5));
  }
}

test('queued tasks retain their device; CPU retry affects only that task', async t => {
  const temporary = await fs.mkdtemp(path.join(os.tmpdir(), 'lakes-task-test-'));
  t.after(() => fs.rm(temporary, { recursive: true, force: true }));
  const handlers = new Map(), inferences = [];
  let window, snapshot = [], ready = false, handlePreview;
  class Window {
    constructor() {
      window = this;
      this.webContents = {
        send: (channel, data) => { if (channel === 'jobs') snapshot = data; },
        setWindowOpenHandler() {}, on() {},
      };
    }
    isDestroyed() { return false; }
    async loadFile() { ready = true; }
  }
  const electron = {
    app: { isPackaged: false, getPath: () => temporary, whenReady: () => Promise.resolve(), on() {} },
    BrowserWindow: Window, dialog: {},
    net: { fetch: async url => new Response(await fs.readFile(fileURLToPath(url))) },
    protocol: { registerSchemesAsPrivileged() {}, handle: (_scheme, handler) => { handlePreview = handler; } },
    ipcMain: { handle: (name, handler) => handlers.set(name, handler) },
  };
  const filtered = [];
  let inferenceStarts = 0, previewStarts = 0;
  function spawn(_python, args) {
    const child = new EventEmitter();
    child.stdout = new PassThrough(); child.stderr = new PassThrough(); child.stdin = new PassThrough();
    child.kill = () => child.emit('close', 1);
    const emit = data => child.stdout.write(JSON.stringify(data) + '\n');
    const finish = code => { child.stdout.end(); child.stderr.end(); child.emit('close', code); };
    if (args[0].endsWith('inspect_devices.py')) {
      setImmediate(() => {
        emit({ automatic: 'cuda', devices: [
          { id: 'cuda', name: 'Test GPU', available: true },
          { id: 'cpu', name: 'CPU', available: true },
        ] }); finish(0);
      });
    } else if (args[0].endsWith('run_inference.py')) {
      assert.equal(args[1], '--serve');
      inferenceStarts++;
      child.stdin.on('data', data => {
        inferences.push({ args: JSON.parse(data.toString()), emit, finish(code) {
          if (code !== 0) finish(code);
          else emit({ worker_complete: true, ok: true });
        } });
      });
    } else if (args[0].endsWith('export_result.py') && args[1] === '--serve') {
      previewStarts++;
      child.stdin.on('data', data => {
        const [kind, folder, ...options] = JSON.parse(data.toString());
        const minimum = options.at(-1);
        if (kind === 'preview') assert.equal(options[options.indexOf('--limit') + 1], '1536');
        filtered.push({ folder, minimum, async finish() {
          const destination = path.join(folder, 'display-' + minimum);
          await fs.mkdir(destination);
          await fs.writeFile(path.join(destination, 'preview.png'), 'filtered');
          await fs.writeFile(path.join(destination, 'thumbnail-prediction.png'), 'filtered thumbnail');
          emit({ worker_complete: true, ok: true });
        } });
      });
    } else { setImmediate(() => finish(0)); }
    return child;
  }
  const main = path.resolve(__dirname, '../main.cjs');
  const realRequire = createRequire(main);
  vm.runInNewContext(await fs.readFile(main, 'utf8'), {
    require: name => name === 'electron' ? electron : name === 'node:child_process' ? { spawn } : realRequire(name),
    __dirname: path.dirname(main), process, console, setTimeout, clearTimeout, URL, Response,
  });
  await until(() => ready);
  const invoke = (name, ...args) => handlers.get(name)({ sender: window.webContents }, ...args);
  await fs.writeFile(path.join(temporary, 'first.tif'), '');
  await fs.writeFile(path.join(temporary, 'second.tif'), '');
  await invoke('set-device', 'cuda');
  await invoke('enqueue-dropped', [path.join(temporary, 'first.tif')]);
  await until(() => inferences.length === 1);
  await invoke('enqueue-dropped', [path.join(temporary, 'second.tif')]);
  await invoke('set-device', 'cpu');
  assert.deepEqual(Array.from(snapshot, job => job.device), ['cuda', 'cuda']);
  inferences[0].emit({ stage: 'device', device: 'cuda', device_name: 'Test GPU' });
  inferences[0].emit({ stage: 'error', message: 'CUDA out of memory' });
  inferences[0].finish(1);
  await until(() => inferences.length === 2);
  const first = snapshot[0];
  assert.equal(first.status, 'failed');
  assert.equal(first.actualDevice, 'cuda');
  assert.match(first.message, /out of memory/);
  assert.equal(inferences[1].args.at(-1), 'cuda');
  await invoke('set-device', 'auto');
  invoke('retry', first.id, 'cpu');
  inferences[1].emit({ stage: 'done', area_m2: 100 });
  inferences[1].finish(0);
  await until(() => filtered.length === 1);
  assert.equal(filtered[0].minimum, '100');
  assert.equal(snapshot[1].status, 'running');
  assert.equal(inferences.length, 2);
  await invoke('set-min-pixels', null, 250);
  await filtered[0].finish();
  await until(() => filtered.length === 2);
  assert.equal(filtered[1].minimum, '250');
  assert.equal(inferences.length, 2);
  await filtered[1].finish();
  await until(() => inferences.length === 3);
  const completed = snapshot[1];
  assert.equal(completed.status, 'done');
  const { prediction } = await invoke('preview-pair', completed.id);
  assert.match(prediction, /minimum=250$/);
  const response = await handlePreview(new Request(prediction));
  assert.equal(await response.text(), 'filtered');
  assert.equal(filtered.length, 2);
  assert.equal(previewStarts, 1);
  await invoke('set-min-pixels', null, 100);
  assert.equal(inferences[2].args.at(-1), 'cpu');
  assert.equal((await invoke('get-devices')).selected, 'auto');
  inferences[2].emit({ stage: 'device', device: 'cpu', device_name: 'CPU' });
  inferences[2].emit({ stage: 'done', area_m2: 100 });
  inferences[2].finish(0);
  await until(() => filtered.length === 3);
  await filtered[2].finish();
  await until(() => snapshot.every(job => job.status === 'done'));
  assert.equal(snapshot[0].deviceName, 'CPU');
  const held = path.join(temporary, 'batch');
  await fs.mkdir(held);
  await fs.writeFile(path.join(held, 'third.tif'), '');
  await invoke('enqueue-dropped', [held]);
  await invoke('set-device', 'cpu');
  invoke('start-pending');
  await until(() => inferences.length === 4);
  assert.equal(inferences[3].args.at(-1), 'cpu');
  assert.equal(inferenceStarts, 3);
  inferences[3].emit({ stage: 'done', area_m2: 100 });
  inferences[3].finish(0);
  await until(() => filtered.length === 4);
  await filtered[3].finish();
  await until(() => snapshot.every(job => job.status === 'done'));

  for (const name of ['fourth.tif', 'fifth.tif', 'sixth.tif']) {
    await fs.writeFile(path.join(temporary, name), '');
    await invoke('enqueue-dropped', [path.join(temporary, name)]);
  }
  await until(() => inferences.length === 5);
  assert.equal(inferenceStarts, 3);
  await invoke('cancel', snapshot[3].id);
  await until(() => inferences.length === 6);
  assert.equal(snapshot[3].status, 'cancelled');
  assert.equal(inferenceStarts, 4);
  inferences[5].emit({ stage: 'done', area_m2: 100, image_pixels: 24_000_000 });
  inferences[5].finish(0);
  await until(() => filtered.length === 5);
  await filtered[4].finish();
  await until(() => inferences.length === 7);
  assert.equal(inferenceStarts, 5);
  inferences[6].finish(1);
  await until(() => snapshot[5].status === 'failed');

  await invoke('set-min-pixels', completed.id, 1);
  const unfiltered = await invoke('preview-pair', completed.id);
  const pending = handlePreview(new Request(unfiltered.prediction));
  await until(() => filtered.length === 6);
  assert.equal(filtered[5].minimum, '1');
  await filtered[5].finish();
  assert.equal(await (await pending).text(), 'filtered');
  assert.equal(previewStarts, 1);
});
