from __future__ import annotations
import csv,json,hashlib,threading,uuid
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from PIL import Image,ImageDraw
import rasterio
from rasterio.transform import from_origin
from .selection_masks import decode_selection

SOURCES={'water':1,'land':0,'ignore':255,'baseline':None,'teacher':None,'original':None}
DRAFT_SOURCES={'seed','fixed050','adaptive','original'}

def initial_draft(packet,arrays,source=None,manual_threshold=0.5):
 try:manual_threshold=float(manual_threshold)
 except (TypeError,ValueError):raise ValueError("阈值须为0到1之间的数值")
 if not np.isfinite(manual_threshold) or not 0<manual_threshold<1:raise ValueError("阈值须大于0且小于1")
 source=source or (packet.get('default_draft_source','fixed050') if packet['scope']=='train' else 'human_empty')
 if source=='human_empty' and packet['scope']!='train':
  return np.full(arrays['valid'].shape,255,'uint8'),source
 if source not in DRAFT_SOURCES:raise ValueError('未知标签底稿')
 if source=='fixed050' and (manual_threshold!=0.5 or packet.get('manual_threshold_from_probability')):
  if 'teacher_probability' not in arrays:raise ValueError('缺少教师概率缓存，无法调整阈值')
  return (arrays['teacher_probability']>=manual_threshold).astype('uint8'),source
 key={'seed':'seed','fixed050':'original','adaptive':'teacher','original':'original'}[source]
 if key not in arrays:raise ValueError('当前审核影像缺少所选标签底稿')
 return arrays[key].astype('uint8',copy=True),source

class RevisionConflict(ValueError):pass

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic_json(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)
def read_csv(path):
 with path.open() as f:return list(csv.DictReader(f))
def csv_write(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))));w.writeheader();w.writerows(rows)

def apply_operations(packet,arrays,ops,draft_source=None,manual_threshold=0.5):
 draft,draft_source=initial_draft(packet,arrays,draft_source,manual_threshold)
 valid=arrays['valid'].astype(bool);h,w=valid.shape;final=draft;reviewed=np.zeros((h,w),bool);provenance=np.zeros((h,w),'uint8')
 if draft_source in {'seed','adaptive'}:provenance[valid]=5 if draft_source=='seed' else 6
 if draft_source=='fixed050' and float(manual_threshold)!=0.5:provenance[valid]=7
 if not isinstance(ops,list) or len(ops)>4000:raise ValueError('最多保存4000次局部操作')
 for op in ops:
  if not isinstance(op,dict):raise ValueError('无效操作')
  if op.get('kind')=='shape':
   source=op.get('source')
   if source not in {'water','land','ignore'}:raise ValueError('智能选区只能由人工确认水体、非水体或忽略')
   (x,y,cw,ch),sel=decode_selection(op.get('selection',{}),valid.shape);sel&=valid[y:y+ch,x:x+cw]
   final[y:y+ch,x:x+cw][sel]=SOURCES[source];reviewed[y:y+ch,x:x+cw][sel]=True;provenance[y:y+ch,x:x+cw][sel]=1
   continue
  kind=op.get('kind');source=op.get('source');points=np.asarray(op.get('points',[]),dtype='float64')
  if kind not in {'brush','polygon'} or source not in SOURCES:raise ValueError('未知工具或标签来源')
  if packet['scope']!='train' and source not in {'water','land','ignore'}:raise ValueError('独立评测标签只接受人工绘制')
  if points.ndim!=2 or points.shape[1]!=2 or len(points)<(3 if kind=='polygon' else 1) or len(points)>20000 or not np.isfinite(points).all():raise ValueError('无效坐标')
  if (points<0).any() or (points[:,0]>w).any() or (points[:,1]>h).any():raise ValueError('坐标超出当前影像')
  radius=float(op.get('radius',1)) if kind=='brush' else 0
  if not np.isfinite(radius) or radius<0.5 and kind=='brush' or radius>128:raise ValueError('笔刷半径须在0.5–128个原始像素之间')
  x0=max(0,int(np.floor(points[:,0].min()-radius-1)));y0=max(0,int(np.floor(points[:,1].min()-radius-1)));x1=min(w,int(np.ceil(points[:,0].max()+radius+2)));y1=min(h,int(np.ceil(points[:,1].max()+radius+2)))
  if x1<=x0 or y1<=y0:continue
  canvas=Image.new('1',(x1-x0,y1-y0));draw=ImageDraw.Draw(canvas);p=[(float(x-x0),float(y-y0)) for x,y in points]
  if kind=='polygon':draw.polygon(p,fill=1)
  else:
   if len(p)>1:draw.line(p,fill=1,width=max(1,round(radius*2)))
   for x,y in p:draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=1)
  sel=np.asarray(canvas,dtype=bool)&valid[y0:y1,x0:x1];view=final[y0:y1,x0:x1]
  if source in {'water','land','ignore'}:view[sel]=SOURCES[source];code=1
  else:
   if source not in arrays:raise ValueError('当前审核影像缺少所选候选标签')
   values=arrays[source];view[sel]=values[y0:y1,x0:x1][sel].astype('uint8');code={'baseline':2,'teacher':3,'original':4}[source]
  reviewed[y0:y1,x0:x1][sel]=True;provenance[y0:y1,x0:x1][sel]=code
 final[~valid]=255;return final,reviewed,provenance

def water_range_difference(arrays,resolution=10):
 valid=arrays['valid'].astype(bool);seed_water=arrays['seed']==1;teacher_water=arrays['teacher']==1
 seed_only=valid&seed_water&~teacher_water;teacher_only=valid&teacher_water&~seed_water
 diff=seed_only|teacher_only;unknown=valid&(arrays['seed']==255);area=float(resolution)**2/1e6
 return dict(disagreement_basis='seed_water_vs_calibrated_teacher_water',disagreement_pixels=int(diff.sum()),disagreement_km2=float(diff.sum()*area),relative_disagreement=float(diff.sum()/max(1,(valid&(seed_water|teacher_water)).sum())),unknown_disagreement_km2=float((diff&unknown).sum()*area),seed_only_km2=float(seed_only.sum()*area),teacher_only_km2=float(teacher_only.sum()*area))

class ReviewStore:
 def __init__(self,root,project_root):
  self.root=Path(root).resolve();self.project=Path(project_root).resolve();self.lock=threading.RLock();self.cache={};self.metric_cache={}
 def packets(self):
  packets=json.loads((self.root/'packets.json').read_text())
  for p in packets:
   if p['scope']!='train':continue
   if p['id'] not in self.metric_cache:
    path=self.root/'packets'/p['id']/'masks.npz'
    assert digest(path)==p['mask_sha256']
    with np.load(path) as data:
     self.metric_cache[p['id']]=dict(disagreement_available=True,**water_range_difference({k:data[k] for k in ['valid','seed','teacher']},p.get('resolution',10))) if {'valid','seed','teacher'}.issubset(data.files) else dict(disagreement_available=False)
   p['metrics']=dict(p.get('metrics',{}),**self.metric_cache[p['id']])
  return packets
 def packet(self,pid):
  p=next((p for p in self.packets() if p['id']==pid),None)
  if p is None:raise KeyError('未登记的审核影像')
  return p
 def arrays(self,pid):
  p=self.packet(pid);path=self.root/'packets'/pid/'masks.npz'
  if pid not in self.cache:
   assert digest(path)==p['mask_sha256']
   with np.load(path) as d:self.cache[pid]={k:d[k].copy() for k in d.files}
   if p['scope']=='train':
    pf=self.root/'probabilities'/(pid+'.npz')
    if pf.exists():
     if p.get('probability_sha256') and digest(pf)!=p['probability_sha256']:raise ValueError('教师概率缓存已变化')
     with np.load(pf) as d:prob=d['teacher'].copy()
     if prob.shape!=self.cache[pid]['valid'].shape or not np.isfinite(prob).all() or prob.min()<0 or prob.max()>1:raise ValueError('教师概率缓存无效')
     self.cache[pid]['teacher_probability']=prob
   while len(self.cache)>2:self.cache.pop(next(iter(self.cache)))
  return self.cache[pid]
 def state(self,pid):
  p=self.packet(pid);f=self.root/'reviews'/pid/'state.json'
  if f.exists():
   result=json.loads(f.read_text());assert result['packet_sha256']==p['mask_sha256'];result.setdefault('draft_source','fixed050' if p['scope']=='train' else 'human_empty');result.setdefault('manual_threshold',0.5);return result
  return dict(manual_threshold=0.5,draft_source=p.get('default_draft_source','fixed050') if p['scope']=='train' else 'human_empty',revision=0,ops=[],complete=False,review_seconds=0,packet_sha256=p['mask_sha256'],reviewed_pixels=0,confirmed_pixels=0)
 def preview(self,pid,ops=None,draft_source=None,manual_threshold=None):
  state=self.state(pid)
  return apply_operations(self.packet(pid),self.arrays(pid),state['ops'] if ops is None else ops,state['draft_source'] if draft_source is None else draft_source,state['manual_threshold'] if manual_threshold is None else manual_threshold)
 def save(self,pid,payload):
  with self.lock:
   packet=self.packet(pid);state=self.state(pid)
   if payload.get('revision')!=state['revision']:raise RevisionConflict('此影像已被另一窗口保存，请重新载入')
   ops=payload.get('ops');draft_source=payload.get('draft_source',state['draft_source']);manual_threshold=payload.get('manual_threshold',state['manual_threshold']);final,reviewed,provenance=apply_operations(packet,self.arrays(pid),ops,draft_source,manual_threshold);manual_threshold=float(manual_threshold)
   draft,_=initial_draft(packet,self.arrays(pid),draft_source,manual_threshold);valid=self.arrays(pid)['valid'].astype(bool)
   seconds=float(payload.get('elapsed_seconds',0))
   if not np.isfinite(seconds) or not 0<=seconds<=8*3600:raise ValueError('无效审核时长')
   complete=payload.get('complete') is True
   if complete and not reviewed.any():raise ValueError('请先明确审核至少一个局部区域')
   if complete and packet['scope']!='train' and not (reviewed&(final!=255)).any():raise ValueError('评测审核需至少确认一个0/1区域')
   if state['revision']>0 and draft_source==state['draft_source'] and complete==state['complete'] and (draft_source!='fixed050' or manual_threshold==state['manual_threshold']):
    # Compare effective annotations, so redundant strokes also remain the same version.
    old_final,old_reviewed,old_provenance=apply_operations(packet,self.arrays(pid),state['ops'],state['draft_source'],state['manual_threshold'])
    if all(np.array_equal(a,b) for a,b in [(final,old_final),(reviewed,old_reviewed),(provenance,old_provenance)]):return dict(state,unchanged=True)
   history=self.root/'reviews'/pid/'history';previous=[int(f.stem.split('_')[-1]) for f in history.glob('revision_*.json')] if history.exists() else []
   next_revision=max([state['revision'],*previous])+1
   result=dict(revision=next_revision,ops=ops,draft_source=draft_source,manual_threshold=manual_threshold,complete=complete,review_seconds=state['review_seconds']+seconds,packet_sha256=packet['mask_sha256'],reviewed_pixels=int(reviewed.sum()),confirmed_pixels=int((reviewed&(final!=255)).sum()),modified_pixels=int(((valid if packet['scope']=='train' else reviewed)&(final!=self.arrays(pid)['original'])).sum()),human_modified_pixels=int((reviewed&(final!=draft)).sum()),draft_changed_pixels=int((valid&(draft!=self.arrays(pid)['original'])).sum()) if packet['scope']=='train' else 0,saved_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),scope=packet['scope'])
   folder=self.root/'reviews'/pid;folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'history'/f"revision_{result['revision']:05d}.json",result)
   np.savez_compressed(folder/'reviewed_latest.npz',final=final,reviewed=reviewed,provenance=provenance)
   atomic_json(folder/'state.json',result);return result
 def listing(self):
  return [dict(p,state={k:v for k,v in self.state(p['id']).items() if k!='ops'}) for p in self.packets()]
 def source_path(self,path):
  if str(path).startswith('/mnt/data/lakes-data/'):return self.project/'data'/str(path)[len('/mnt/data/lakes-data/'):]
  for prefix in ['/home/lake/lakes/','/Users/cm/projects/yan01/lakes/']:
   if str(path).startswith(prefix):return self.project/str(path)[len(prefix):]
  p=Path(path);return p if p.is_absolute() else self.project/p
 def _raw_scene(self,packet,rows):
  raw=None;valid=np.zeros((packet['height'],packet['width']),bool)
  for r in rows:
   if r['sample_id']!=packet['sample_id']:continue
   expected=packet.get('source_npz_sha256',{}).get(r['patch_id'])
   if expected and digest(self.source_path(r['npz_path']))!=expected['sha256']:raise ValueError('源patch已变化，停止导出以避免错位标签')
   with np.load(self.source_path(r['npz_path'])) as d:im=d['image'];v=d['valid'].astype(bool)
   if raw is None:raw=np.zeros((im.shape[0],packet['height'],packet['width']),im.dtype)
   x=round((float(r['bounds_left'])-packet['left'])/10);y=round((packet['top']-float(r['bounds_top']))/10);raw[:,y:y+256,x:x+256][:,v]=im[:,v];valid[y:y+256,x:x+256]|=v
  if raw is None:raise ValueError('找不到源影像')
  return raw,valid
 def export(self,queue):
  if queue not in {'active','random','evaluation'}:raise ValueError('未知导出队列')
  with self.lock:
   protocol=json.loads((self.root/'protocol.json').read_text());source={k:self.source_path(v['path']) for k,v in protocol['source_manifests'].items()}
   for k,f in source.items():assert digest(f)==protocol['source_manifests'][k]['sha256']
   packets=[p for p in self.packets() if queue in p['groups'] and self.state(p['id'])['complete']]
   if not packets:raise ValueError('本队列还没有已完成的人工审核，不能导出空数据集')
   export_id=queue+'_'+datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6];out=self.root/'exports'/export_id;out.mkdir(parents=True);allrows={k:read_csv(v) for k,v in source.items()};updated={};lineage=[];skips=[]
   scopes=['validation','test'] if queue=='evaluation' else ['train']
   for scope in scopes:
    rows=allrows[scope];masks={};human={};prov={};origdata={};drafts={}
    for packet in [p for p in packets if p['scope']==scope]:
     saved=self.state(packet['id']);final,reviewed,provenance=self.preview(packet['id']);raw,sv=self._raw_scene(packet,rows)
     draft,_=initial_draft(packet,self.arrays(packet['id']),saved['draft_source'],saved['manual_threshold']);valid=self.arrays(packet['id'])['valid'].astype(bool)
     applied=reviewed if scope!='train' or np.array_equal(draft[valid],self.arrays(packet['id'])['original'][valid]) else valid
     for i,r in enumerate(rows):
      if r['product_date']!=packet['date'] or r['crs']!=packet['crs']:continue
      x=round((float(r['bounds_left'])-packet['left'])/10);y=round((packet['top']-float(r['bounds_top']))/10);x0=max(0,x);y0=max(0,y);x1=min(packet['width'],x+256);y1=min(packet['height'],y+256)
      if x1<=x0 or y1<=y0:continue
      si=np.s_[y0:y1,x0:x1];ti=np.s_[y0-y:y1-y,x0-x:x1-x];sel=applied[si]
      if not sel.any():continue
      if i not in origdata:
       with np.load(self.source_path(r['npz_path'])) as d:origdata[i]={k:d[k].copy() for k in d.files}
      data=origdata[i];sel=sel&data['valid'][ti].astype(bool)&sv[si]
      if not sel.any():continue
      if not np.array_equal(data['image'][:,ti[0],ti[1]][:,sel],raw[:,si[0],si[1]][:,sel]):
       skips.append(dict(patch_id=r['patch_id'],review=packet['id'],reason='same_date_different_optical_pixels_not_propagated'));continue
      if i not in masks:masks[i]=data['mask'].copy() if scope=='train' else np.full(data['mask'].shape,255,'uint8');human[i]=np.zeros(data['mask'].shape,bool);prov[i]=np.zeros(data['mask'].shape,'uint8')
      old=human[i][ti]&sel
      if old.any() and not np.array_equal(masks[i][ti][old],final[si][old]):raise ValueError('同日期地理重叠的人工标签冲突')
      masks[i][ti][sel]=final[si][sel];human[i][ti][sel]|=reviewed[si][sel];prov[i][ti][sel]=provenance[si][sel];drafts.setdefault(i,set()).add(saved['draft_source']+('@'+format(saved['manual_threshold'],'.6g') if saved['draft_source']=='fixed050' and saved['manual_threshold']!=0.5 else ''))
     del raw
    exported=[]
    for i,r in enumerate(rows):
     row=dict(r)
     if i in masks:
      data=origdata[i];name=hashlib.sha256(r['patch_id'].encode()).hexdigest()[:24];mask=masks[i];valid=data['valid'].astype(bool);mask[~valid]=255
      f=out/'patches'/scope/(name+'.npz');f.parent.mkdir(parents=True,exist_ok=True);data.update(mask=mask,reviewed=human[i],label_source=prov[i]);np.savez_compressed(f,**data)
      tif=f.with_suffix('.tif')
      with rasterio.open(tif,'w',driver='GTiff',height=256,width=256,count=1,dtype='uint8',crs=r['crs'],transform=from_origin(float(r['bounds_left']),float(r['bounds_top']),10,10),nodata=255,compress='deflate') as ds:ds.write(mask,1)
      row.update(npz_path=str(f.relative_to(self.project)),label_path=str(tif.relative_to(self.project)),label_fingerprint=digest(tif),label_source='human_reviewed_incremental' if scope=='train' else 'human_gold_ROI',label_sources='human_and_selected_draft' if scope=='train' else 'human_only',draft_sources=json.dumps(sorted(drafts[i])),water_ratio_valid=float((valid&(mask==1)).sum()/max(1,valid.sum())),labeled_ratio=float((valid&(mask!=255)).sum()/max(1,valid.sum())),source_npz_path=r['npz_path'],source_label_path=r.get('label_path',''),source_D_npz_path=r['npz_path'],source_D_label_path=r.get('label_path',''),human_reviewed_pixels=int(human[i].sum()),human_confirmed_pixels=int((human[i]&(mask!=255)).sum()),water_pixels=int((valid&(mask==1)).sum()),ignore_pixels=int((valid&(mask==255)).sum()))
      lineage.append(dict(split=scope,patch_id=r['patch_id'],reviewed_pixels=int(human[i].sum()),mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),source_npz_sha256=digest(self.source_path(r['npz_path'])),exported_npz_sha256=digest(f)))
     elif scope!='train':continue
     exported.append(row)
    csv_write(out/'splits'/f'{scope}.csv',exported);updated[scope]=len(exported)
   if queue!='evaluation':
    assert updated['train']==len(allrows['train'])
    for scope in ['validation','test']:
     dest=out/'splits'/f'{scope}.csv';dest.write_bytes(source[scope].read_bytes());assert digest(dest)==digest(source[scope])
    # Terrain belongs to this workspace's source experiment, never to another province.
    reference=protocol.get('slope_index');index_path=None;expected_sha=None
    if reference:
     if isinstance(reference,dict):
      if not reference.get('path') or not reference.get('sha256'):raise ValueError('坡度索引配置缺少路径或校验值')
      index_path=self.source_path(reference['path']);expected_sha=reference['sha256']
     elif isinstance(reference,str):index_path=self.source_path(reference)
     else:raise ValueError('坡度索引配置格式无效')
     if not index_path.is_file():raise ValueError('本工作区配置的坡度索引不存在')
    else:
     index_path=next((parent/'slope/index.json' for parent in source['train'].resolve().parents if (parent/'slope/index.json').is_file()),None)
    if index_path is not None:
     index_sha=digest(index_path)
     if expected_sha and index_sha!=expected_sha:raise ValueError('本工作区坡度索引校验失败')
     index=json.loads(index_path.read_text());newrows=read_csv(out/'splits/train.csv');byid={r['patch_id']:r for r in newrows}
     if not isinstance(index.get('patches'),dict):raise ValueError('本工作区坡度索引缺少patch清单')
     for e in lineage:
      if e['patch_id'] not in index['patches']:raise ValueError('本工作区坡度索引未覆盖已审核patch')
      entry=index['patches'][e['patch_id']];entry['mask_sha256']=e['mask_sha256'];entry['npz_path']=byid[e['patch_id']]['npz_path']
     index['manifest_sha256']=digest(out/'splits/train.csv')
     index['review_source_index']=dict(path=str(index_path),sha256=index_sha)
     atomic_json(out/'slope/index.json',index)
   result=dict(id=export_id,queue=queue,scope='training_only' if queue!='evaluation' else 'evaluation_only_never_train',patch_counts=updated,reviewed_packets=len(packets),packet_versions=[dict(id=p['id'],revision=self.state(p['id'])['revision'],draft_source=self.state(p['id'])['draft_source'],manual_threshold=self.state(p['id'])['manual_threshold']) for p in packets],review_seconds=sum(self.state(p['id'])['review_seconds'] for p in packets),lineage=lineage,skipped_distinct_imagery=skips,original_files_modified=False,source_manifests=protocol['source_manifests'],training_started=False)
   atomic_json(out/'export.json',result);return dict(id=export_id,path=str(out),patch_counts=updated,reviewed_packets=len(packets),training_started=False)
