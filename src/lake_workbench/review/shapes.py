"""SAM2 interactive shape proposals from same-date RGB only, never water pseudo labels."""
from pathlib import Path
import base64,importlib.util,io,json,os,sys,threading,time
import numpy as np
from PIL import Image
from scipy.ndimage import label,binary_erosion,distance_transform_edt,gaussian_gradient_magnitude,gaussian_filter
from .selection_masks import encode_selection

def local_boundary_candidates(rgb,valid,positive,negative,target_size):
 """Generic click-seeded appearance/edge flood, independent of water semantics."""
 if float(np.std(rgb.astype('float32'),axis=(0,1)).max())<1:return
 image=gaussian_filter(rgb.astype('float32')/255,sigma=(.6,.6,0))
 h,w=valid.shape;yy,xx=np.indices((h,w));cost=np.full((h,w),np.inf);distance=np.full((h,w),np.inf)
 for py,px in positive:
  color=np.median(image[max(0,py-1):py+2,max(0,px-1):px+2].reshape(-1,3),axis=0)
  cost=np.minimum(cost,np.sqrt(np.mean((image-color)**2,axis=2)))
  distance=np.minimum(distance,np.hypot(yy-py,xx-px))
 gradient=gaussian_gradient_magnitude(image.mean(axis=2),.8)
 cost+=.25*gradient+.02*np.maximum(0,distance/max(1,target_size/2)-1)
 if negative:
  neg=np.full((h,w),np.inf)
  for py,px in negative:neg=np.minimum(neg,np.sqrt(np.mean((image-image[py,px])**2,axis=2)))
  cost=np.where(neg<.8*cost,np.inf,cost)
 for threshold in [.035,.06,.10]:
  mask=(cost<threshold)&valid
  for py,px in negative:mask[py,px]=False
  cc,_=label(mask,np.ones((3,3),'uint8'));codes={int(cc[py,px]) for py,px in positive}-{0}
  mask=np.isin(cc,list(codes))&mask
  if mask.any() and all(mask[py,px] for py,px in positive):yield mask

def shape_quality(mask,rgb,positive,sam_score,target_size):
 """Rank geometry/visible boundaries, not water class or a water probability."""
 area=int(mask.sum());h,w=mask.shape;ys,xs=np.nonzero(mask)
 # Nearest include point anchors locality; several points can support a long shape.
 distance=np.full(area,np.inf)
 for py,px in positive:distance=np.minimum(distance,np.hypot(ys-py,xs-px))
 locality=float(np.mean(distance)/max(target_size/2,1))
 boundary=mask&~binary_erosion(mask)
 gray=rgb.astype('float32').mean(axis=2)/255
 gradient=gaussian_gradient_magnitude(gray,1)
 reference=max(float(np.percentile(gradient,85)),.015)
 edge=float(np.clip(gradient[boundary].mean()/reference,0,1)) if boundary.any() else 0
 border=np.zeros_like(mask);border[[0,-1],:]=True;border[:,[0,-1]]=True
 touch=float((boundary&border).sum()/max(1,boundary.sum()))
 coverage=area/max(1,h*w)
 tiny=max(0.,1-area/max(9.,target_size*target_size*.002))
 interior=distance_transform_edt(mask)
 anchored=float(np.mean([min(1.,interior[py,px]/3) for py,px in positive]))
 # Generic clicked-object appearance, with no predefined water colors/classes.
 samples=[]
 for py,px in positive:
  patch=rgb[max(0,py-1):min(h,py+2),max(0,px-1):min(w,px+2)]
  samples.append(np.median(patch.reshape(-1,3),axis=0)/255)
 colors=rgb[mask].astype('float32')/255
 color_distance=np.min(np.stack([np.mean((colors-c)**2,axis=1) for c in samples]),axis=0)
 consistency=float(np.exp(-color_distance/(.10**2)).mean())
 rank=float(.42*np.clip(sam_score,0,1)+.35*consistency+.16*edge+.10*anchored-.28*max(0,locality-1)-.45*touch-.65*max(0,(coverage-.7)/.3)-.45*tiny)
 warnings=[]
 if coverage>.8:warnings.append('候选覆盖大部分范围，建议缩小目标或加排除点')
 if tiny>0:warnings.append('候选很小，可能只选中了点击附近的零碎像素')
 if touch>.15:warnings.append('候选触及范围边缘，可扩大范围检查边界')
 return dict(rank_score=round(rank,5),edge_score=round(edge,4),appearance_score=round(consistency,4),coverage=round(coverage,4),warning='；'.join(warnings))

class ShapeUnavailable(ValueError):pass
class ShapeBusy(ValueError):pass

class ShapeSelector:
 def __init__(self,project):
  self.folder=Path(project)/'data/models/review_shapes';self.lock=threading.Lock();self.predictor=None;self.image_key=None;self.device=None
 def status(self):
  ready=(self.folder/'sam2.1_hiera_tiny.pt').is_file() and (self.folder/'sam2_code/sam2/build_sam.py').is_file() and importlib.util.find_spec('hydra') is not None
  return dict(ready=ready,model='SAM 2.1 Tiny',loaded=self.predictor is not None,device=self.device,source='当前日期RGB；形状/外观提示；不读取教师mask、OSM或水体指数')
 def _load(self):
  if self.predictor is not None:return
  if not self.status()['ready']:raise ShapeUnavailable('智能选区模型尚未就绪，请检查SAM2代码、依赖和权重。')
  os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1');sys.path.insert(0,str(self.folder/'sam2_code'))
  import torch
  from sam2.build_sam import build_sam2
  from sam2.sam2_image_predictor import SAM2ImagePredictor
  self.device='mps' if torch.backends.mps.is_available() else 'cpu'
  torch.set_num_threads(2)
  model=build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml',str(self.folder/'sam2.1_hiera_tiny.pt'),device=self.device,apply_postprocessing=False)
  self.predictor=SAM2ImagePredictor(model,max_hole_area=0,max_sprinkle_area=0)
 def propose(self,image_path,valid,body):
  if not self.lock.acquire(blocking=False):raise ShapeBusy('智能选区正在计算，请稍候再试')
  try:
   started=time.monotonic();bounds=body.get('bounds');points=body.get('points');h,w=valid.shape
   target_size=body.get('target_size',128);boxed=body.get('boxed',False)
   if type(target_size) is not int or target_size not in [64,128,256,512]:raise ValueError('目标大小应为64、128、256或512像素')
   if type(boxed) is not bool:raise ValueError('框选提示格式无效')
   if not isinstance(bounds,list) or len(bounds)!=4 or any(type(v) is not int for v in bounds):raise ValueError('请先框定选区范围')
   x,y,cw,ch=bounds
   if x<0 or y<0 or cw<8 or ch<8 or max(cw,ch)>2048 or x+cw>w or y+ch>h:raise ValueError('选区范围无效；边长应为8至2048像素')
   if not isinstance(points,list) or not 1<=len(points)<=64:raise ValueError('请添加1至64个包含/排除点')
   coords=[];signs=[]
   for point in points:
    if not isinstance(point,list) or len(point)!=3:raise ValueError('点击格式无效')
    px,py,sign=point
    if type(px) not in (int,float) or type(py) not in (int,float) or not np.isfinite([px,py]).all() or type(sign) is not int or sign not in [0,1]:raise ValueError('点击格式无效')
    if not x<=px<x+cw or not y<=py<y+ch:raise ValueError('点击超出框选范围，请重新框定')
    if not valid[int(py),int(px)]:raise ValueError('请点击有效影像内部')
    coords.append([px-x,py-y]);signs.append(sign)
   if not any(signs):raise ValueError('至少需要一个加入选区的点')
   self._load();import torch
   image_path=Path(image_path);key=(str(image_path),image_path.stat().st_mtime_ns,*bounds);cached=key==self.image_key
   with Image.open(image_path) as image:rgb=np.array(image.convert('RGB').crop((x,y,x+cw,y+ch)))
   crop_valid=valid[y:y+ch,x:x+cw];positive=[(int(py),int(px)) for (px,py),sign in zip(coords,signs) if sign];negative=[(int(py),int(px)) for (px,py),sign in zip(coords,signs) if not sign]
   include=np.array([p for p,sign in zip(coords,signs) if sign])
   # User rectangles become real SAM box prompts; automatic boxes explore local scales.
   prompts=[('点击',None)]
   if boxed:prompts.append(('手动框选',np.array([0,0,cw-1,ch-1],dtype='float32')))
   else:
    for factor in [.65,1.,1.6]:
     radius=target_size*factor/2
     lo=np.maximum(include.min(axis=0)-radius,[0,0]);hi=np.minimum(include.max(axis=0)+radius,[cw-1,ch-1])
     prompts.append(('局部边界',np.array([*lo,*hi],dtype='float32')))
   proposals=[]
   with torch.inference_mode():
    if not cached:self.predictor.set_image(rgb);self.image_key=key
    for origin,box in prompts:
     masks,scores,_=self.predictor.predict(point_coords=np.array(coords,'float32'),point_labels=np.array(signs,'int32'),box=box,multimask_output=True)
     for index in range(len(scores)):
      mask=np.asarray(masks[index],bool)&crop_valid
      components,_=label(mask,np.ones((3,3),'uint8'));codes={int(components[py,px]) for py,px in positive}-{0}
      mask=np.isin(components,list(codes))&mask
      if not mask.any() or not all(mask[py,px] for py,px in positive) or any(mask[py,px] for py,px in negative):continue
      quality=shape_quality(mask,rgb,positive,float(scores[index]),target_size)
      proposals.append((mask,float(scores[index]),origin,quality))
   for mask in local_boundary_candidates(rgb,crop_valid,positive,negative,target_size):
    # Neutral model-quality term; geometry and appearance rank this alternative.
    quality=shape_quality(mask,rgb,positive,.55,target_size)
    proposals.append((mask,None,'局部边界生长',quality))
   proposals.sort(key=lambda p:p[3]['rank_score'],reverse=True)
   results=[];kept=[]
   for mask,score,origin,quality in proposals:
    # Near-identical variants should not crowd out useful alternative boundaries.
    if any((mask&old).sum()/max(1,(mask|old).sum())>.96 for old in kept):continue
    kept.append(mask);rgba=np.zeros((ch,cw,4),'uint8');rgba[mask]=[255,40,200,155];buffer=io.BytesIO();Image.fromarray(rgba).save(buffer,format='PNG',compress_level=1)
    selection=encode_selection(mask,bounds);selection.update(model='RGB-boundary-grow-v1' if origin=='局部边界生长' else 'SAM2.1-Hiera-Tiny',points=points,target_size=target_size,prompt=origin)
    results.append(dict(selection=selection,pixels=int(mask.sum()),score=score,origin=origin,**quality,overlay='data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()))
    if len(results)>=6:break
   return dict(candidates=results,embedding_cached=cached,device=self.device,seconds=round(time.monotonic()-started,3),message='' if results else '没有找到符合所有点击的选区，请加点或重新框定范围。')
  finally:self.lock.release()
