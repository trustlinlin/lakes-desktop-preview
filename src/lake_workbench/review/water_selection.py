"""Local province Global models as explicitly confirmed review selections."""
from __future__ import annotations
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import threading
import time
from zipfile import BadZipFile
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.ndimage import label

from .core import digest
from .selection_masks import encode_selection
from .shapes import ShapeBusy


@lru_cache(maxsize=32)
def _weight_digest(path: str, mtime: int, size: int) -> str:
    return digest(Path(path))


def water_component(probability, valid, bounds, points, threshold):
    """Return only predicted-water components supported by include clicks."""
    x,y,w,h=bounds
    mask=(probability[y:y+h,x:x+w]>=threshold)&valid[y:y+h,x:x+w]
    components,_=label(mask,np.ones((3,3),'uint8'))
    positives=[(int(py)-y,int(px)-x) for px,py,sign in points if sign]
    negatives=[(int(py)-y,int(px)-x) for px,py,sign in points if not sign]
    codes={int(components[py,px]) for py,px in positives}
    if 0 in codes:
        return None,'包含点处未被该模型预测为水体；可调低手动阈值、更换模型或使用笔刷。'
    if any(int(components[py,px]) in codes for py,px in negatives):
        return None,'排除点与包含点位于同一预测水体内；可调高阈值尝试拆分，或用笔刷局部修边。'
    return np.isin(components,list(codes))&mask,''


class WaterModelSelector:
    def __init__(self,store,lock=None):
        self.store=store
        self.lock=lock or threading.Lock()
        self.cache=store.root/'cache/selection_models'
        self.prepared={}

    def entries(self):
        path=self.store.project/'config/review_selection_models.json'
        if not path.is_file():return []
        return json.loads(path.read_text())['models']

    def entry(self,model_id):
        item=next((e for e in self.entries() if e['id']==model_id),None)
        if item is None:raise ValueError('未登记的选区模型')
        path=(self.store.project/item['model_path']).resolve()
        if not path.is_relative_to(self.store.project) or not path.is_file():raise ValueError('选区模型权重不可用')
        return item,path

    def profile(self,item,path,verify=False):
        from lake_workbench.models.thresholds import calibration_profile
        profile=calibration_profile(path,verify=verify)
        expected=item.get('profile_id')
        if expected and (not profile or profile['id']!=expected):raise ValueError('模型专属校准配置不可用，请检查模型清单')
        return profile if expected else None

    def listing(self):
        result=[]
        for item in self.entries():
            try:
                entry,path=self.entry(item['id']);profile=self.profile(entry,path)
            except ValueError:continue
            result.append(dict(id=item['id'],label=item['label'],province=item['province'],
                               input_bands=item['input_bands'],calibrated=profile is not None,
                               note=item.get('note',''),model_path=item['model_path']))
        return result

    def assembled_input(self,pid,names):
        from .model_inputs import assemble_review_input
        key=(pid,tuple(names));previous=self.prepared.get(key)
        def signature(paths):
            return [(str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in paths]
        if previous:
            try:
                if signature(previous['paths'])==previous['signature']:return previous['value']
            except OSError:pass
        value=assemble_review_input(self.store,pid,names);identity=value[2]
        if 'source_manifest' in identity:
            dependencies=[identity['source_manifest'],*identity['source_npz'],*identity['slope_indices'],*identity['slope_files']]
            paths=[self.store.source_path(e['path']).resolve() for e in dependencies]
            paths.extend([self.store.root/'protocol.json',self.store.root/'packets.json',self.store.root/'packets'/pid/'masks.npz'])
            self.prepared[key]=dict(paths=paths,signature=signature(paths),value=value)
            while len(self.prepared)>2:self.prepared.pop(next(iter(self.prepared)))
        return value

    def probability(self,pid,item,path):
        from lake_workbench.models.runtime import load_model_checkpoint
        from lake_workbench.models.features import feature_names
        from lake_workbench.models.comparison import predict_tiled
        image,valid,identity=self.assembled_input(pid,item['input_bands'])
        stat=path.stat();sha=_weight_digest(str(path),stat.st_mtime_ns,stat.st_size)
        if sha!=item['model_sha256']:raise ValueError('Global权重与审核白名单不一致，请核对模型版本')
        identity=dict(input=identity,weight_sha256=sha,inference='native-tile256-stride128-hann-floor001-v1')
        key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        cache=self.cache/(key+'.npz')
        if cache.is_file():
            try:
                with np.load(cache,allow_pickle=False) as data:prob=data['probability'].copy()
                if prob.shape==valid.shape and np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all():return prob,valid,sha,True,'cached'
            except (OSError,ValueError,KeyError,EOFError,BadZipFile):pass
        os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
        model=load_model_checkpoint(path,device='auto')
        if feature_names(model.config,model.in_channels)!=item['input_bands']:raise ValueError('模型真实输入波段与选区清单不一致，已停止推理')
        if model.config.get('routing_profile'):raise ValueError('此处仅支持Global单模型')
        prob=predict_tiled(model,image,valid,batch_size=4).astype('float32')
        if prob.shape!=valid.shape or not np.isfinite(prob).all() or ((prob<0)|(prob>1)).any():raise ValueError('模型返回无效概率图')
        self.cache.mkdir(parents=True,exist_ok=True)
        tmp=cache.with_suffix('.tmp')
        with tmp.open('wb') as stream:np.savez_compressed(stream,probability=prob)
        tmp.replace(cache)
        return prob,valid,sha,False,str(model.device)

    def propose(self,pid,body):
        if not self.lock.acquire(blocking=False):raise ShapeBusy('选区正在计算，请稍候再试')
        try:
            started=time.monotonic();item,path=self.entry(body.get('model_id'))
            packet=self.store.packet(pid);bounds=body.get('bounds');points=body.get('points')
            if not isinstance(bounds,list) or len(bounds)!=4 or any(type(v) is not int for v in bounds):raise ValueError('选区范围无效')
            x,y,w,h=bounds
            if min(x,y)<0 or min(w,h)<8 or max(w,h)>2048 or x+w>packet['width'] or y+h>packet['height']:raise ValueError('选区范围超出影像或尺寸无效')
            valid=self.store.arrays(pid)['valid'].astype(bool)
            if not isinstance(points,list) or not 1<=len(points)<=64:raise ValueError('请添加1至64个包含/排除点')
            for point in points:
                if not isinstance(point,list) or len(point)!=3:raise ValueError('点击格式无效')
                px,py,sign=point
                if type(px) not in (int,float) or type(py) not in (int,float) or not np.isfinite([px,py]).all() or type(sign) is not int or sign not in [0,1]:raise ValueError('点击格式无效')
                if not x<=px<x+w or not y<=py<y+h or not valid[int(py),int(px)]:raise ValueError('请在有效选区内部点击')
            if not any(p[2] for p in points):raise ValueError('至少需要一个包含点')
            strategy=body.get('model_strategy','calibrated_adaptive' if item.get('profile_id') else 'manual')
            if strategy not in {'manual','calibrated_adaptive'}:raise ValueError('未知模型阈值策略')
            threshold=body.get('model_threshold',.5)
            if type(threshold) not in (int,float) or not math.isfinite(threshold) or not 0<threshold<1:raise ValueError('手动阈值必须大于0且小于1')
            profile=self.profile(item,path,verify=strategy=='calibrated_adaptive')
            if strategy=='calibrated_adaptive' and profile is None:raise ValueError('该模型未发布适配当前推理方式的校准参数，请使用手动阈值')
            prob,valid,sha,cached,device=self.probability(pid,item,path)
            rule=dict(strategy=strategy,threshold=float(threshold))
            if strategy=='calibrated_adaptive':
                from lake_workbench.models.thresholds import calibrated_rule
                rule.update(calibrated_rule(prob[valid],profile['a'],profile['b']),profile_id=profile['id'])
            mask,message=water_component(prob,valid,bounds,points,rule['threshold']);results=[]
            if mask is not None and mask.any():
                selection=encode_selection(mask,bounds)
                selection.update(model=item['label'],model_id=item['id'],model_path=item['model_path'],model_sha256=sha,
                                 threshold=rule,points=points,source='human_confirmed_model_water')
                warning=''
                if mask[[0,-1],:].any() or mask[:,[0,-1]].any():warning='水体触及选区边缘，可扩大目标大小或重新框选以检查完整边界'
                rgba=np.zeros((h,w,4),'uint8');rgba[mask]=[255,40,200,155];buffer=io.BytesIO();Image.fromarray(rgba).save(buffer,format='PNG',compress_level=1)
                results.append(dict(selection=selection,pixels=int(mask.sum()),score=None,origin=item['label'],warning=warning,
                                    overlay='data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()))
            return dict(candidates=results,embedding_cached=cached,probability_cached=cached,device=device,
                        threshold=rule,model_label=item['label'],seconds=round(time.monotonic()-started,3),message=message)
        finally:self.lock.release()
