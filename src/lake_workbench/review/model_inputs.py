"""Reconstruct frozen review packets for real optical/terrain model inference.

No display PNGs, labels, downloads, or zero-filled stand-in slope channels are
used as model features. All dependencies participate in the returned identity.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from lake_workbench.models.features import OPTICAL, assemble_features
from .core import digest, read_csv


def _path_identity(store, path: Path, sha256: str) -> dict:
    try:
        name = str(path.resolve().relative_to(store.project))
    except ValueError:
        name = str(path.resolve())
    return {"path": name, "sha256": sha256}


def _slope_indices(store, manifest: Path, explicit=None):
    """Read the nearest experiment slope index and its explicitly linked sources."""
    expected=None
    if explicit:
        expected=explicit.get('sha256') if isinstance(explicit,dict) else None
        initial=store.source_path(explicit['path'] if isinstance(explicit,dict) else explicit)
        if not initial.is_file():raise ValueError('工作区配置的坡度索引不存在')
    else:
        initial = next((p / 'slope/index.json' for p in manifest.parents
                        if (p / 'slope/index.json').is_file()), None)
    if initial is None:
        raise ValueError('该审核数据缺少原生坡度索引，不能用零值代替坡度')
    visited = set()
    indices = []
    entries = {}

    def visit(path, expected=None):
        path = store.source_path(path).resolve()
        if path in visited:
            return
        if not path.is_file():
            # Linked source indices may be absent after a transfer. The primary
            # index may already contain every needed patch; never skip missing NPYs.
            return
        sha = digest(path)
        if expected and sha != expected:
            raise ValueError(f'坡度来源索引校验失败：{path.name}')
        visited.add(path)
        document = json.loads(path.read_text())
        indices.append(_path_identity(store, path, sha))
        for patch_id, entry in document.get('patches', {}).items():
            entries.setdefault(patch_id, entry)
        for key in ['source_index', 'reused_index', 'new_index']:
            if document.get(key):
                visit(document[key], document.get(key + '_sha256'))

    visit(initial,expected)
    return entries, indices


def assemble_review_input(store, pid, feature_names):
    """Return native CHW float32 features, bool validity and JSON cache identity."""
    names = list(feature_names)
    if not names or any(name not in OPTICAL + ['slope_degrees'] for name in names):
        raise ValueError(f'不支持的模型输入通道：{names}')
    packet = store.packet(pid)
    protocol = json.loads((store.root / 'protocol.json').read_text())
    source = packet.get('gallery_manifest') or protocol['source_manifests'][packet['scope']]
    manifest = store.source_path(source['path']).resolve()
    manifest_sha = digest(manifest)
    if manifest_sha != source['sha256']:
        raise ValueError('源数据清单已变化，不能复用原审核影像')
    rows = sorted((r for r in read_csv(manifest)
                   if r['sample_id'] == packet['sample_id']
                   and (not packet.get('gallery_manifest') or r['patch_id'] in packet['patch_ids'])),
                  key=lambda r: r['patch_id'])
    if not rows:
        raise ValueError('找不到当前审核影像的源patch')
    if len({r['patch_id'] for r in rows}) != len(rows):
        raise ValueError('源数据清单含重复patch ID')
    if packet.get('patch_ids') is not None and set(packet['patch_ids']) != {r['patch_id'] for r in rows}:
        raise ValueError('当前审核影像的patch清单已变化')
    if float(packet.get('resolution', 10)) != 10:
        raise ValueError('当前审核输入仅支持原生10米patch网格')
    raw, valid = store._raw_scene(packet, rows)
    if raw.shape != (5, packet['height'], packet['width']):
        raise ValueError('源影像五光谱维度与审核网格不符')
    frozen_valid = store.arrays(pid)['valid'].astype(bool)
    if not np.array_equal(valid, frozen_valid):
        raise ValueError('源patch有效范围与审核影像不符')

    slope_index = packet.get('gallery_slope_index') or protocol.get('slope_index')
    index, index_identity = _slope_indices(store, manifest, slope_index) if 'slope_degrees' in names else ({}, [])
    slope_sum = np.zeros(valid.shape, 'float64') if index_identity else None
    slope_count = np.zeros(valid.shape, 'uint32') if index_identity else None
    inputs, slopes = [], []
    expected_sources = packet.get('source_npz_sha256', {})
    for row in rows:
        if row['crs'] != packet['crs'] or row['product_date'] != packet['date']:
            raise ValueError('源patch日期或坐标系与审核影像不符')
        dx = (float(row['bounds_left']) - float(packet['left'])) / 10
        dy = (float(packet['top']) - float(row['bounds_top'])) / 10
        if not np.isclose(dx, round(dx), atol=1e-6, rtol=0) or not np.isclose(dy, round(dy), atol=1e-6, rtol=0):
            raise ValueError('源patch与审核像元网格未对齐')
        x, y = round(dx), round(dy)
        if (float(row['bounds_right']) - float(row['bounds_left']) != 2560
                or float(row['bounds_top']) - float(row['bounds_bottom']) != 2560
                or x < 0 or y < 0 or x + 256 > packet['width'] or y + 256 > packet['height']):
            raise ValueError('源patch范围与256像素审核网格不符')
        path = store.source_path(row['npz_path']).resolve()
        sha = digest(path)
        expected = expected_sources.get(row['patch_id'])
        if expected and sha != expected['sha256']:
            raise ValueError('源patch校验失败，不能使用变化后的影像')
        with np.load(path) as data:
            image, patch_valid = data['image'], data['valid'].astype(bool)
        if image.shape != (5, 256, 256) or patch_valid.shape != (256, 256):
            raise ValueError('源patch不是五光谱256像素数据')
        if not np.isfinite(image[:, patch_valid]).all():
            raise ValueError('源patch有效像元包含无效光谱值')
        window = np.s_[y:y + 256, x:x + 256]
        if not np.array_equal(raw[:, window[0], window[1]][:, patch_valid], image[:, patch_valid]):
            raise ValueError('相交patch的原始光谱数据不一致')
        inputs.append(dict(patch_id=row['patch_id'], **_path_identity(store, path, sha)))
        if 'slope_degrees' not in names:
            continue
        entry = index.get(row['patch_id'])
        if not entry or not entry.get('path') or not entry.get('sha256'):
            raise ValueError(f"缺少patch {row['patch_id']}的原生坡度，不能用零值代替")
        slope_path = store.source_path(entry['path']).resolve()
        if not slope_path.is_file():
            raise ValueError(f"坡度缓存缺失：{row['patch_id']}")
        slope_sha = digest(slope_path)
        if slope_sha != entry['sha256']:
            raise ValueError(f"坡度缓存校验失败：{row['patch_id']}")
        if entry.get('crs') and entry['crs'] != row['crs']:
            raise ValueError('坡度缓存坐标系不符')
        expected_bounds = [float(row[k]) for k in ['bounds_left', 'bounds_bottom', 'bounds_right', 'bounds_top']]
        if entry.get('bounds') is not None and not np.allclose(entry['bounds'], expected_bounds, atol=1e-6, rtol=0):
            raise ValueError('坡度缓存范围与源patch不符')
        if entry.get('valid_sha256') and hashlib.sha256(patch_valid.tobytes()).hexdigest() != entry['valid_sha256']:
            raise ValueError('坡度缓存有效像元与源patch不符')
        slope = np.load(slope_path, allow_pickle=False)
        if slope.shape != (256, 256) or not np.isfinite(slope[patch_valid]).all() or np.any((slope[patch_valid] < 0) | (slope[patch_valid] > 90)):
            raise ValueError('坡度缓存维度或有效角度不符')
        slope_sum[window][patch_valid] += slope[patch_valid]
        slope_count[window][patch_valid] += 1
        slopes.append(dict(patch_id=row['patch_id'], **_path_identity(store, slope_path, slope_sha)))
    slope = None
    if 'slope_degrees' in names:
        if np.any(valid & (slope_count == 0)):
            raise ValueError('坡度未覆盖当前影像的全部有效像元')
        slope = np.divide(slope_sum, slope_count, out=np.zeros_like(slope_sum), where=slope_count > 0).astype('float32')
    features = assemble_features(raw, names, slope)
    identity = dict(version='review-native-input-v1', packet_id=pid,
                    geometry={k: packet[k] for k in ['left', 'top', 'width', 'height', 'crs']},
                    input_features=names, source_manifest=_path_identity(store, manifest, manifest_sha),
                    source_npz=inputs, slope_indices=index_identity, slope_files=slopes,
                    valid_sha256=hashlib.sha256(valid.tobytes()).hexdigest(),
                    features_sha256=hashlib.sha256(features.tobytes()).hexdigest())
    return features, valid, identity
