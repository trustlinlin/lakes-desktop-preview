const { copyFile, mkdir, readdir, rename, rm, stat } = require('node:fs/promises');
const path = require('node:path');
const { randomUUID } = require('node:crypto');

// DEM preparation writes locks and slope caches, so bundled read-only tiles must
// live in userData before inference. Never replace an existing user's tile.
async function prepareTrialTerrain(bundled, destination) {
  const source = path.join(bundled, 'copernicus_glo30');
  const entries = await readdir(source, { withFileTypes: true }).catch(error => {
    if (error.code === 'ENOENT') return [];
    throw error;
  });
  for (const entry of entries) {
    if (!entry.isFile() || !/\.tif$/i.test(entry.name)) continue;
    const target = path.join(destination, 'copernicus_glo30', entry.name);
    if (await stat(target).then(() => true, error => {
      if (error.code === 'ENOENT') return false;
      throw error;
    })) continue;
    await mkdir(path.dirname(target), { recursive: true });
    const temporary = target + '.' + randomUUID() + '.tmp';
    try {
      await copyFile(path.join(source, entry.name), temporary);
      await rename(temporary, target);
    } finally { await rm(temporary, { force: true }); }
  }
}

module.exports = { prepareTrialTerrain };
