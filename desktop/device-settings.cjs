const { mkdir, readFile, rename, rm, writeFile } = require('node:fs/promises');
const path = require('node:path');
const { randomUUID } = require('node:crypto');

const choices = ['auto', 'cuda', 'mps', 'cpu'];

function createDeviceSettings({ filename, probe }) {
  let selected = 'auto';
  let inspection;
  let saving = Promise.resolve();
  async function get(refresh = false) {
    if (!inspection || refresh) {
      inspection = Promise.resolve().then(probe).catch(error => { inspection = undefined; throw error; });
    }
    const report = await inspection;
    const resolved = report.devices.find(item => item.id === (selected === 'auto' ? report.automatic : selected));
    return { ...report, selected, resolved: resolved?.available ? resolved : null,
      warning: resolved?.available ? '' : `已保存的设备不可用：${resolved?.reason || selected}。请选择其他设备。` };
  }
  return {
    get selected() { return selected; },
    async load() {
      try {
        const settings = JSON.parse(await readFile(filename(), 'utf8'));
        if (choices.includes(settings.device)) selected = settings.device;
      } catch (error) {
        if (error.code !== 'ENOENT') console.warn('无法读取推理设备设置', error);
      }
    },
    get,
    set(value) {
      const operation = saving.then(async () => {
        if (!choices.includes(value)) throw new Error('无效的推理设备');
        const report = await get();
        const device = report.devices.find(item => item.id === value);
        if (value !== 'auto' && !device?.available) throw new Error(device?.reason || '设备不可用');
        const target = filename();
        const temporary = target + '.' + randomUUID();
        await mkdir(path.dirname(target), { recursive: true });
        try {
          await writeFile(temporary, JSON.stringify({ device: value }));
          await rename(temporary, target);
          selected = value;
        } finally { await rm(temporary, { force: true }); }
        return get();
      });
      saving = operation.catch(() => {});
      return operation;
    },
  };
}

module.exports = { createDeviceSettings };
