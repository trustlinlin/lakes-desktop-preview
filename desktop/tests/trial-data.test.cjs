const { test } = require('node:test');
const assert = require('node:assert/strict');
const { mkdtemp, mkdir, writeFile, readFile, readdir, rm } = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const { prepareTrialTerrain } = require('../trial-data.cjs');

test('first launch copies bundled DEM to writable data and preserves existing tiles', async t => {
  const folder = await mkdtemp(path.join(os.tmpdir(), 'lakes-trial-test-'));
  t.after(() => rm(folder, { recursive: true, force: true }));
  const source = path.join(folder, 'bundle');
  const target = path.join(folder, 'userData', 'terrain');
  await mkdir(path.join(source, 'copernicus_glo30'), { recursive: true });
  await writeFile(path.join(source, 'copernicus_glo30', 'tile.tif'), 'original');
  await prepareTrialTerrain(source, target);
  const tile = path.join(target, 'copernicus_glo30', 'tile.tif');
  assert.equal(await readFile(tile, 'utf8'), 'original');
  await writeFile(tile, 'user tile');
  await prepareTrialTerrain(source, target);
  assert.equal(await readFile(tile, 'utf8'), 'user tile');
  assert.deepEqual(await readdir(path.dirname(tile)), ['tile.tif']);
  await prepareTrialTerrain(path.join(folder, 'absent'), target);
});
