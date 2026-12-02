"""Prepare a province-neutral review workspace from explicit frozen samples.

This is a data conversion command, not a sampler, label generator or trainer.
It never overwrites an existing workspace or edits a source patch.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
from PIL import Image
from pyproj import CRS, Transformer
from shapely.geometry import box
from shapely.ops import transform
from shapely.strtree import STRtree

from .core import atomic_json, digest, read_csv

SCOPES = ('train', 'validation', 'test')
FIELDS = ('patch_id', 'sample_id', 'site_id', 'npz_path', 'product_date', 'crs',
          'bounds_left', 'bounds_bottom', 'bounds_right', 'bounds_top')
IDENTIFIER = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,199}\Z')


def _path(project: Path, value) -> Path:
    if isinstance(value, dict):
        value = value['path']
    name = str(value)
    for prefix in ['/home/lake/lakes/', '/Users/cm/projects/yan01/lakes/']:
        if name.startswith(prefix):
            return (project / name[len(prefix):]).resolve()
    path = Path(name)
    return (path if path.is_absolute() else project / path).resolve()


def _name(project: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(project))
    except ValueError:
        return str(path.resolve())


def _bounds(row) -> tuple[float, float, float, float]:
    values = tuple(float(row[key]) for key in ['bounds_left', 'bounds_bottom', 'bounds_right', 'bounds_top'])
    if not all(math.isfinite(v) for v in values):
        raise ValueError('patch范围包含非有限坐标')
    left, bottom, right, top = values
    if not math.isclose(right - left, 2560, abs_tol=1e-6, rel_tol=0) or not math.isclose(top - bottom, 2560, abs_tol=1e-6, rel_tol=0):
        raise ValueError('源patch必须是原生10米、256×256像素范围')
    return values


def _read_manifests(project, source):
    if not isinstance(source, dict) or set(source) != set(SCOPES):
        raise ValueError('必须分别提供train、validation、test三个源清单')
    rows, manifests = {}, {}
    patch_ids, sites, samples = {}, {}, {}
    for scope in SCOPES:
        path = _path(project, source[scope])
        data = read_csv(path)
        with path.open(newline='') as stream:
            fields = csv.DictReader(stream).fieldnames or []
        missing = set(FIELDS) - set(fields)
        if missing:
            raise ValueError(f'{scope}清单缺少字段：{sorted(missing)}')
        for row in data:
            if any(not row.get(key) for key in FIELDS):
                raise ValueError(f'{scope}清单存在空必需字段')
            for key in ['patch_id', 'sample_id']:
                if not IDENTIFIER.fullmatch(row[key]):
                    raise ValueError(f'无效{key}：仅允许安全的字母、数字、点、下划线和连字符')
            patch = row['patch_id']
            if patch in patch_ids:
                raise ValueError(f'重复patch ID：{patch}')
            patch_ids[patch] = scope
            for key, known in [('site_id', sites), ('sample_id', samples)]:
                value = row[key]
                if value in known and known[value] != scope:
                    raise ValueError(f'{key}跨集合重复，可能泄漏：{value}')
                known[value] = scope
            crs = CRS.from_user_input(row['crs'])
            if not crs.is_projected or not crs.axis_info or any(abs(a.unit_conversion_factor - 1) > 1e-9 for a in crs.axis_info[:2]):
                raise ValueError('源patch须使用以米为单位的投影坐标系')
            _bounds(row)
        rows[scope] = data
        manifests[scope] = dict(path=_name(project, path), sha256=digest(path))
    return rows, manifests


def _check_spatial_separation(rows):
    """Check every source footprint, independent of date or selected samples."""
    geometries, owners, patch_ids = [], [], []
    converters = {}
    for scope in SCOPES:
        for row in rows[scope]:
            crs = row['crs']
            if crs not in converters:
                converters[crs] = Transformer.from_crs(crs, 'EPSG:6933', always_xy=True).transform
            geometry = transform(converters[crs], box(*_bounds(row)))
            if not geometry.is_valid or not np.isfinite(geometry.bounds).all():
                raise ValueError('源patch坐标无法转换为空间检查范围')
            geometries.append(geometry)
            owners.append(scope)
            patch_ids.append(row['patch_id'])
    if not geometries:
        raise ValueError('三个源清单均为空')
    tree = STRtree(geometries)
    for i, geometry in enumerate(geometries):
        for j in tree.query(geometry, predicate='intersects'):
            j = int(j)
            if j >= i or owners[i] == owners[j]:
                continue
            # Merely touching patch edges is allowed; positive area is rejected.
            if geometry.intersection(geometries[j]).area > 1e-4:
                raise ValueError(f'集合空间相交，停止准备：{owners[j]}/{patch_ids[j]} 与 {owners[i]}/{patch_ids[i]}')


def _selections(spec, rows):
    selections = spec.get('selections')
    if not isinstance(selections, list) or not selections:
        raise ValueError('selections须为非空的明确样本清单；本命令不自动挑选或重新划分数据')
    by_sample = {scope: defaultdict(list) for scope in SCOPES}
    for scope, values in rows.items():
        for row in values:
            by_sample[scope][row['sample_id']].append(row)
    selected, known = [], set()
    for item in selections:
        if not isinstance(item, dict):
            raise ValueError('无效的selection记录')
        scope = item.get('scope')
        sample = item.get('sample_id')
        if scope not in SCOPES or sample not in by_sample[scope]:
            raise ValueError(f'找不到指定集合中的sample：{scope}/{sample}')
        if sample in known:
            raise ValueError('同一sample只能登记一次；请把多个队列写入groups')
        known.add(sample)
        groups = item.get('groups')
        allowed = {'active', 'random'} if scope == 'train' else {'evaluation'}
        if not isinstance(groups, list) or not groups or any(type(g) is not str or g not in allowed for g in groups) or len(groups) != len(set(groups)):
            raise ValueError('训练样本只能进入active/random，验证测试样本只能进入evaluation')
        selected.append((item, sorted(by_sample[scope][sample], key=lambda r: r['patch_id'])))
    return selected


def _display(raw, valid, bands):
    values = raw[bands].transpose(1, 2, 0)
    lo = np.percentile(values[valid], 2, axis=0)
    hi = np.percentile(values[valid], 98, axis=0)
    rgb = (np.clip((values - lo) / np.maximum(hi - lo, 1), 0, 1) * 255).astype('uint8')
    rgb[~valid] = 255
    return Image.fromarray(rgb)


def _packet(project, folder, selected, rows):
    scope = selected['scope']
    if len({(r['product_date'], r['crs'], r['site_id']) for r in rows}) != 1:
        raise ValueError('同一sample必须是同日期、同坐标系、同site的影像')
    left = min(float(r['bounds_left']) for r in rows)
    top = max(float(r['bounds_top']) for r in rows)
    width_f = (max(float(r['bounds_right']) for r in rows) - left) / 10
    height_f = (top - min(float(r['bounds_bottom']) for r in rows)) / 10
    if not np.isclose([width_f, height_f], np.rint([width_f, height_f]), atol=1e-6, rtol=0).all():
        raise ValueError('源patch未对齐10米像元网格')
    w, h = round(width_f), round(height_f)
    if max(w, h) > 8192 or w * h > 16_777_216:
        raise ValueError('选中sample范围过大，请先按局部范围准备审核样本')
    raw = np.zeros((5, h, w), 'float32')
    valid = np.zeros((h, w), bool)
    mask = np.full((h, w), 255, 'uint8')
    sources = {}
    for row in rows:
        x_f = (float(row['bounds_left']) - left) / 10
        y_f = (top - float(row['bounds_top'])) / 10
        if not np.isclose([x_f, y_f], np.rint([x_f, y_f]), atol=1e-6, rtol=0).all():
            raise ValueError('源patch未对齐10米像元网格')
        x, y = round(x_f), round(y_f)
        path = _path(project, row['npz_path'])
        sha = digest(path)
        with np.load(path, allow_pickle=False) as data:
            image, labels, patch_valid = data['image'], data['mask'], data['valid']
        if image.shape != (5, 256, 256) or labels.shape != (256, 256) or patch_valid.shape != (256, 256):
            raise ValueError('源NPZ必须包含五光谱image及256×256 mask/valid')
        if not np.isin(patch_valid, [0, 1]).all() or not np.isin(labels, [0, 1, 255]).all():
            raise ValueError('源valid只能为0/1，mask只能为0/1/255')
        patch_valid = patch_valid.astype(bool)
        if not np.isfinite(image[:, patch_valid]).all():
            raise ValueError('有效像元包含无效光谱值')
        image = image.astype('float32')
        win = np.s_[y:y + 256, x:x + 256]
        overlap = valid[win] & patch_valid
        if overlap.any() and (not np.array_equal(raw[:, win[0], win[1]][:, overlap], image[:, overlap])
                              or not np.array_equal(mask[win][overlap], labels[overlap])):
            raise ValueError('相交patch的光谱或标签不一致，不能静默覆盖')
        raw[:, win[0], win[1]][:, patch_valid] = image[:, patch_valid]
        mask[win][patch_valid] = labels[patch_valid].astype('uint8')
        valid[win] |= patch_valid
        sources[row['patch_id']] = dict(path=_name(project, path), sha256=sha)
    if not valid.any():
        raise ValueError('选中sample没有有效影像像元')
    folder.mkdir(parents=True)
    np.savez_compressed(folder / 'masks.npz', valid=valid, original=mask, seed=mask)
    for name, bands in [('rgb', [2, 1, 0]), ('nir', [3, 2, 1]), ('swir', [4, 3, 2])]:
        _display(raw, valid, bands).save(folder / f'{name}.png')
    train = scope == 'train'
    capabilities = dict(draft_sources=['seed'] if train else ['human_empty'],
                        overlays=['none', 'human', 'original', 'seed', 'unknown', 'reviewed'] if train else ['none', 'human', 'reviewed'],
                        sources=['water', 'land', 'ignore', 'original'] if train else ['water', 'land', 'ignore'],
                        manual_teacher_threshold=False)
    packet = dict(id=selected['sample_id'], sample_id=selected['sample_id'], site=rows[0]['site_id'],
                  date=rows[0]['product_date'], scope=scope, groups=selected['groups'],
                  crs=rows[0]['crs'], left=left, top=top, width=w, height=h, resolution=10,
                  product_name=rows[0].get('product_name', selected['sample_id']), patch_ids=[r['patch_id'] for r in rows],
                  source_npz_sha256=sources, mask_sha256=digest(folder / 'masks.npz'),
                  default_draft_source='seed' if train else 'human_empty', capabilities=capabilities,
                  metrics=dict(disagreement_available=False), ready=True)
    atomic_json(folder / 'packet.json', packet)
    return packet


def prepare_workspace(spec: dict, output: Path, project: Path) -> dict:
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('输出工作区已存在，拒绝覆盖；请使用新的目录')
    if not isinstance(spec, dict) or not isinstance(spec.get('name'), str) or not spec['name'].strip():
        raise ValueError('必须提供工作区name')
    if not isinstance(spec.get('province'), str) or not spec['province'].strip():
        raise ValueError('必须提供province')
    rows, manifests = _read_manifests(project, spec.get('source_manifests'))
    _check_spatial_separation(rows)
    selected = _selections(spec, rows)
    slope = None
    if spec.get('slope_index'):
        path = _path(project, spec['slope_index'])
        document = json.loads(path.read_text())
        if not isinstance(document.get('patches'), dict):
            raise ValueError('坡度索引缺少patches映射')
        slope = dict(path=_name(project, path), sha256=digest(path))
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{output.name}.prepare-', dir=output.parent))
    try:
        packets = [_packet(project, staging / 'packets' / item['sample_id'], item, values)
                   for item, values in selected]
        counts = Counter(g for p in packets for g in p['groups'])
        protocol = dict(version=1, status='ready', source_manifests=manifests, training=False,
                        preparation='explicit-selected-samples-v1',
                        source_labels='Imported NPZ labels; no teacher/baseline predictions generated or implied.',
                        spatial_audit=dict(all_source_manifests_checked=True, cross_split_overlap=False,
                                           site_ids_disjoint=True, boundary_touch_allowed=True),
                        selection=dict(**dict(counts), packets=len(packets),
                                       unique_training_review_sites=len({p['site'] for p in packets if p['scope'] == 'train'}),
                                       evaluation_packets=sum(p['scope'] != 'train' for p in packets),
                                       rule='explicit user-provided sample selection; not automatic disagreement ranking'),
                        ui=dict(name=spec['name'].strip(), province=spec['province'].strip(),
                                draft_labels=dict(seed='导入训练标签', fixed050='导入训练标签', human_empty='人工评测：未标注忽略'),
                                queues=[dict(id='active', label='分歧审核'), dict(id='random', label='随机对照'), dict(id='evaluation', label='独立评测')]))
        if slope:
            protocol['slope_index'] = slope
        atomic_json(staging / 'packets.json', packets)
        atomic_json(staging / 'protocol.json', protocol)
        atomic_json(staging / 'preparation_spec.json', spec)
        # rename cannot replace an existing nonempty workspace. Recheck even if
        # another process created the target while source validation was running.
        if output.exists():
            raise ValueError('输出目录在准备期间已出现，拒绝覆盖')
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return dict(root=str(output), packets=len(packets), queues=dict(counts), original_files_modified=False,
                training_started=False)


def main():
    parser = argparse.ArgumentParser(description='从明确选择的原生patch准备通用人工审核工作区；不采样、不训练、不覆盖')
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    try:
        result = prepare_workspace(json.loads(args.spec.read_text()), args.output, args.project)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f'准备失败：{error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
