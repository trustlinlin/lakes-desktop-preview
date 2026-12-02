"""Bounded cached Esri imagery, aligned to the exact native review viewport."""
from __future__ import annotations
import io,math,os,threading,time,uuid
from pathlib import Path
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor,as_completed,TimeoutError
import numpy as np
import requests
from PIL import Image
from affine import Affine
from rasterio.warp import transform_bounds,reproject
from rasterio.enums import Resampling
from lake_workbench.automatic_labels.basemap import bounded_tile_range,WEB_MERCATOR_LIMIT

TILE_URL='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
class SatelliteUnavailable(ValueError):pass

def view_grid(packet,view):
 x,y,w,h=[float(view[k]) for k in ['x','y','w','h']];ow,oh=int(view['ow']),int(view['oh']);r=float(packet.get('resolution',10))
 left=packet['left']+x*r;top=packet['top']-y*r;right=left+w*r;bottom=top-h*r
 transform=Affine(w*r/ow,0,left,0,-h*r/oh,top)
 bounds=transform_bounds(packet['crs'],'EPSG:4326',left,bottom,right,top,densify_pts=21)
 return transform,bounds,(oh,ow)

class SatelliteBasemap:
 def __init__(self,cache_dir):
  self.cache_dir=Path(cache_dir);self.pool=ThreadPoolExecutor(max_workers=8,thread_name_prefix='review-satellite');self.local=threading.local();self.failures={};self.pending={};self.tile_cache=OrderedDict();self.view_cache=OrderedDict();self.lock=threading.Lock();self.proxy=os.environ.get('LAKES_SATELLITE_PROXY',os.environ.get('LAKES_OSM_PROXY','')).strip()
 def _remember_tile(self,key,payload):
  with self.lock:
   self.tile_cache[key]=payload;self.tile_cache.move_to_end(key)
   while len(self.tile_cache)>128:self.tile_cache.popitem(last=False)
  return payload
 def _tile(self,z,x,y):
  with self.lock:
   if (z,x,y) in self.tile_cache:
    self.tile_cache.move_to_end((z,x,y));return self.tile_cache[(z,x,y)]
  key=(z,x,y);path=self.cache_dir/str(z)/str(x)/(str(y)+'.jpg')
  if path.exists():
   try:
    payload=path.read_bytes()
    with Image.open(io.BytesIO(payload)) as im:im.verify()
    return self._remember_tile(key,payload)
   except (OSError,ValueError):pass
  with self.lock:
   if time.monotonic()-self.failures.get(key,-100)<15:return None
  try:
   if not hasattr(self.local,'session'):
    session=requests.Session();session.trust_env=False
    if self.proxy:session.proxies={'http':self.proxy,'https':self.proxy}
    self.local.session=session
   response=self.local.session.get(TILE_URL.format(z=z,x=x,y=y),timeout=(2,5),headers={'User-Agent':'LakesWorkbench/0.1'})
   response.raise_for_status();payload=response.content
   if len(payload)>8*1024*1024:raise ValueError('瓦片过大')
   with Image.open(io.BytesIO(payload)) as im:
    if im.size!=(256,256):raise ValueError('无效瓦片尺寸')
    im.verify()
   path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp');temp.write_bytes(payload);temp.replace(path)
   return self._remember_tile(key,payload)
  except (requests.RequestException,OSError,ValueError):
   with self.lock:self.failures[key]=time.monotonic()
   return None
 def _tile_future(self,z,x,y):
  with self.lock:
   self.pending={k:f for k,f in self.pending.items() if not f.done()}
   key=(z,x,y)
   if key not in self.pending:self.pending[key]=self.pool.submit(self._tile,z,x,y)
   return self.pending[key]
 def render(self,packet,view):
  key=tuple(packet.get(k) for k in ['id','crs','left','top','resolution','width','height'])+tuple(view[k] for k in ['x','y','w','h','ow','oh'])
  with self.lock:
   if key in self.view_cache:
    self.view_cache.move_to_end(key);image,meta=self.view_cache[key];return image.copy(),dict(meta)
  image,meta=self._render(packet,view)
  if not meta['missing_tiles']:
   with self.lock:
    self.view_cache[key]=(image.copy(),dict(meta));self.view_cache.move_to_end(key)
    while len(self.view_cache)>8:self.view_cache.popitem(last=False)
  return image,meta
 def _render(self,packet,view):
  target,_,shape=view_grid(packet,view)
  x,y,w,h=[float(view[k]) for k in ['x','y','w','h']]
  x0,y0=max(0,x),max(0,y);x1,y1=min(packet['width'],x+w),min(packet['height'],y+h)
  if x1<=x0 or y1<=y0:
   return Image.new('RGBA',(shape[1],shape[0]),'white'),dict(provider='Esri World Imagery',zoom=0,tiles=0,missing_tiles=0,valid_pixels=0,attribution='Tiles © Esri')
  _,bounds,_=view_grid(packet,dict(x=x0,y=y0,w=x1-x0,h=y1-y0,ow=1,oh=1))
  lat=(bounds[1]+bounds[3])/2;ground_resolution=max(target.a,-target.e);zoom=max(4,min(19,round(math.log2(156543.03392804097*max(.05,math.cos(math.radians(lat)))/max(.1,ground_resolution)))))
  zoom,tiles=bounded_tile_range(bounds,zoom,max_tiles=25);xmin=min(x for x,y in tiles);xmax=max(x for x,y in tiles);ymin=min(y for x,y in tiles);ymax=max(y for x,y in tiles)
  mosaic=np.zeros(((ymax-ymin+1)*256,(xmax-xmin+1)*256,3),'uint8');source_valid=np.zeros(mosaic.shape[:2],'uint8');available=0
  futures={self._tile_future(zoom,x,y):(x,y) for x,y in tiles}
  try:
   for future in as_completed(futures,timeout=12):
    payload=future.result();x,y=futures[future]
    if payload is None:continue
    with Image.open(io.BytesIO(payload)) as tile:a=np.asarray(tile.convert('RGB'))
    window=np.s_[(y-ymin)*256:(y-ymin+1)*256,(x-xmin)*256:(x-xmin+1)*256];mosaic[window]=a;source_valid[window]=1;available+=1
  except TimeoutError:pass  # Shared downloads finish into cache for the next viewport.
  if not available:raise SatelliteUnavailable('卫星瓦片加载失败，请检查网络或切换RGB底图；可配置LAKES_SATELLITE_PROXY。')
  span=2*WEB_MERCATOR_LIMIT/(2**zoom);source=Affine(span/256,0,-WEB_MERCATOR_LIMIT+xmin*span,0,-span/256,WEB_MERCATOR_LIMIT-ymin*span)
  rgb=np.zeros((*shape,3),'uint8');valid=np.zeros(shape,'uint8')
  for band in range(3):reproject(mosaic[...,band],rgb[...,band],src_transform=source,src_crs='EPSG:3857',dst_transform=target,dst_crs=packet['crs'],resampling=Resampling.bilinear)
  reproject(source_valid,valid,src_transform=source,src_crs='EPSG:3857',dst_transform=target,dst_crs=packet['crs'],resampling=Resampling.nearest)
  rgb[valid==0]=[245,245,245]
  return Image.fromarray(rgb).convert('RGBA'),dict(provider='Esri World Imagery',zoom=zoom,tiles=len(tiles),missing_tiles=len(tiles)-available,valid_pixels=int((valid>0).sum()),attribution='Tiles © Esri')
