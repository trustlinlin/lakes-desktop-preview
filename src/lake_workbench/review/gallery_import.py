"""Import registered gallery patches into the local manual-review service."""

import hashlib
import json
import shutil
import tempfile
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from .core import ReviewStore, atomic_json, digest, read_csv
from .prepare import _packet, _path

SOURCE_ID = 'hunan-e-k5-c0'
SOURCE = 'outputs/hunan_E_seed255_gt20_water_lt10_kmeans_20261118/k5/cluster_0/train.csv'
QUEUE = 'gallery'


def source_config(project, source):
    if source == SOURCE_ID:
        return dict(manifest=SOURCE,
                    slope_index='outputs/hunan_spatial_E_teacher_effb0_calibrated_20261108/source_slope_index.json')
    registry = project / 'config/gallery_candidate_sources.json'
    sources = json.loads(registry.read_text()) if registry.is_file() else {}
    if not isinstance(source, str) or source not in sources:
        raise ValueError('未登记的图册样本来源')
    return sources[source]


def workspace_members(store, source):
    source_config(store.project, source)
    with store.lock:
        packets = json.loads((store.root / 'packets.json').read_text())
    aliases = {source, SOURCE_ID} if source == 'province-hunan-unknown' else {source}
    return {p['patch_ids'][0]: p['id'] for p in packets if p.get('gallery_source') in aliases}


def candidate(project, source, patch_id):
    config = source_config(project, source)
    if not isinstance(patch_id, str):
        raise ValueError('未登记的图册样本来源')
    for row in read_csv(project / config['manifest']):
        if row['patch_id'] == patch_id and row['spatial_split'] == 'train':
            return dict(row, gallery_source=source, gallery_config=config)
    raise KeyError('该 patch 不在对应省份的训练候选清单中')


def gallery_rgb(project, packet):
    if packet.get('gallery_source') != SOURCE_ID or len(packet.get('patch_ids', ())) != 1:
        return None
    row = candidate(project, SOURCE_ID, packet['patch_ids'][0])
    root = (project / SOURCE).parents[2].resolve()
    thumbnail = Path(row['thumbnail'])
    path = (root / thumbnail.with_name(thumbnail.stem + '.hunan-rgb.png')).resolve()
    return path if path.is_relative_to(root) and path.is_file() else None


def _teacher_layer(project, row, valid):
    native = row.get('water_mask_path')
    if native and _path(project, native).is_file():
        with np.load(_path(project, native), allow_pickle=False) as data:
            water = data['water']
            if water.shape != valid.shape or not np.array_equal(data['valid'], valid):
                raise ValueError('教师掩膜与原种子网格不一致')
            return water > 0
    overlay = row['gallery_config'].get('teacher_overlays', {}).get(row['patch_id'])
    if overlay:
        with Image.open(_path(project, overlay['path'])) as image:
            water = np.asarray(image.convert('RGBA'))[:, :, 3] > 0
        if water.shape != valid.shape or (water & ~valid).any() or int(water.sum()) != overlay['pixels']:
            raise ValueError('教师叠加图与原种子网格或审计记录不一致')
        return water
    raise ValueError('该 patch 的原始教师掩膜尚未下载')


def _append_packet(store, row):
    patch_id = row['patch_id']
    packet_id = 'gallery_' + hashlib.sha256(patch_id.encode()).hexdigest()[:24]
    with store.lock:
        index = store.root / 'packets.json'
        packets = json.loads(index.read_text())
        if any(p['id'] == packet_id for p in packets):
            return packet_id, False

        seed_path = row.get('source_seed_npz_path') or row.get('source_C_npz_path') or row['npz_path']
        if not _path(store.project, seed_path).is_file():
            raise ValueError('该 patch 的原始五光谱和种子缓存尚未下载')
        seed_row = dict(row, npz_path=seed_path)
        folder = store.root / 'packets' / packet_id
        with tempfile.TemporaryDirectory(dir=store.root) as temp:
            staging = Path(temp) / 'packet'
            packet = _packet(store.project, staging, {
                'sample_id': packet_id, 'scope': 'train', 'groups': [QUEUE],
            }, [seed_row])
            packet['sample_id'] = row['sample_id']
            packet['gallery_source'] = row['gallery_source']
            config = row['gallery_config']
            manifest = config['manifest']
            packet['gallery_manifest'] = dict(path=manifest, sha256=digest(store.project / manifest))
            if config.get('slope_index'):
                packet['gallery_slope_index'] = config['slope_index']
            archive = staging / 'masks.npz'
            with np.load(archive, allow_pickle=False) as data:
                layers = {key: data[key] for key in data.files}
            teacher = _teacher_layer(store.project, row, layers['valid'])
            layers['teacher'] = np.where(layers['valid'], teacher, 255).astype('uint8')
            np.savez_compressed(archive, **layers)
            packet['mask_sha256'] = digest(archive)
            capabilities = packet['capabilities']
            capabilities['draft_sources'].append('adaptive')
            capabilities['sources'].append('teacher')
            atomic_json(staging / 'packet.json', packet)
            folder.parent.mkdir(parents=True, exist_ok=True)
            staging.rename(folder)
            try:
                atomic_json(index, packets + [packet])
            except BaseException:
                shutil.rmtree(folder)
                raise
    return packet_id, True


def import_patch(registry, source, patch_id, workspace=None, name=None):
    if registry.config is None:
        raise ValueError('请通过工作区配置启动审核服务')
    row = candidate(registry.project, source, patch_id)
    if (workspace is None) == (name is None):
        raise ValueError('请选择一个现有工作区或输入新工作区名称')
    with registry.lock:
        if name is None:
            if not isinstance(workspace, str):
                raise ValueError('无效的工作区')
            packet, added = _append_packet(registry.context(workspace).store, row)
            return dict(workspace=workspace, packet=packet, added=added)

        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
            raise ValueError('请输入 1 到 80 个字符的工作区名称')
        name = name.strip()
        document = json.loads(registry.config.read_text())
        matching = next((item for item in document['workspaces'] if item.get('label') == name), None)
        if matching:
            raise ValueError('该工作区名称已存在，请在列表中选择或换一个名称')

        workspace = 'gallery_' + uuid.uuid4().hex[:16]
        root = registry.project / 'outputs' / 'gallery_review_workspaces' / workspace
        root.mkdir(parents=True)
        try:
            atomic_json(root / 'protocol.json', {
                'version': 1, 'source_manifests': {}, 'ui': {'name': name, 'province': row['region']},
            })
            atomic_json(root / 'packets.json', [])
            packet, added = _append_packet(ReviewStore(root, registry.project), row)
            document['workspaces'].append(dict(
                id=workspace, label=name, province=row['region'], root=str(root.relative_to(registry.project)),
            ))
            atomic_json(registry.config, document)
        except BaseException:
            shutil.rmtree(root)
            raise
        return dict(workspace=workspace, packet=packet, added=added)
