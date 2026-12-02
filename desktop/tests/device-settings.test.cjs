const { test } = require('node:test');
const assert = require('node:assert/strict');
const { mkdtemp, rm, writeFile } = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { createDeviceSettings } = require('../device-settings.cjs');

test('device preferences validate, persist, and retain unavailable explicit choices', async t => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'lakes-device-test-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  let available = true;
  const options = {
    filename: () => path.join(directory, 'settings.json'),
    probe: async () => ({ automatic: available ? 'cuda' : 'cpu', devices: [
      { id: 'cuda', name: 'Test GPU', available, reason: available ? '' : 'GPU disconnected' },
      { id: 'cpu', name: 'CPU', available: true },
    ] }),
  };
  const settings = createDeviceSettings(options);
  await settings.load();
  assert.equal(settings.selected, 'auto');
  assert.equal((await settings.get()).resolved.id, 'cuda');
  await settings.set('cuda');
  const restarted = createDeviceSettings(options);
  await restarted.load();
  assert.equal(restarted.selected, 'cuda');
  available = false;
  const report = await restarted.get(true);
  assert.equal(report.resolved, null);
  assert.match(report.warning, /GPU disconnected/);
  await assert.rejects(restarted.set('cuda'), /GPU disconnected/);
  await assert.rejects(restarted.set('invalid'), /无效/);
  await restarted.set('cpu');
  assert.equal((await restarted.get()).resolved.id, 'cpu');
  await Promise.all([restarted.set('auto'), restarted.set('cpu')]);
  const final = createDeviceSettings(options);
  await final.load();
  assert.equal(final.selected, 'cpu');
  await writeFile(options.filename(), 'not-json');
  const warning = t.mock.method(console, 'warn', () => {});
  const corrupt = createDeviceSettings(options);
  await corrupt.load();
  assert.equal(corrupt.selected, 'auto');
  assert.equal(warning.mock.callCount(), 1);
});

test('failed detection can be retried', async () => {
  let attempts = 0;
  const settings = createDeviceSettings({ filename: () => '', probe: async () => {
    if (++attempts === 1) throw new Error('missing Python');
    return { automatic: 'cpu', devices: [{ id: 'cpu', name: 'CPU', available: true }] };
  } });
  await assert.rejects(settings.get(), /missing Python/);
  assert.equal((await settings.get()).resolved.id, 'cpu');
});
