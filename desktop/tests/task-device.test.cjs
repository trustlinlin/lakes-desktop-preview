const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const vm = require('node:vm');
const { createRequire } = require('node:module');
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
  let window, snapshot = [], ready = false;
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
    BrowserWindow: Window, dialog: {}, net: {},
    protocol: { registerSchemesAsPrivileged() {}, handle() {} },
    ipcMain: { handle: (name, handler) => handlers.set(name, handler) },
  };
  function spawn(_python, args) {
    const child = new EventEmitter();
    child.stdout = new PassThrough(); child.stderr = new PassThrough();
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
      inferences.push({ args, emit, finish });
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
  await until(() => inferences.length === 3);
  assert.equal(inferences[2].args.at(-1), 'cpu');
  assert.equal((await invoke('get-devices')).selected, 'auto');
  inferences[2].emit({ stage: 'device', device: 'cpu', device_name: 'CPU' });
  inferences[2].emit({ stage: 'done', area_m2: 100 });
  inferences[2].finish(0);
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
  inferences[3].emit({ stage: 'done', area_m2: 100 });
  inferences[3].finish(0);
  await until(() => snapshot.every(job => job.status === 'done'));
});
