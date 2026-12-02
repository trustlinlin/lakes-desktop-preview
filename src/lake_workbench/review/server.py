"""Loopback-only human review with explicitly isolated workspace contexts."""
import argparse,json,io,math,mimetypes
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlsplit,parse_qs,unquote
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from .core import ReviewStore,RevisionConflict
from .workspaces import WorkspaceRegistry
from .gallery_import import SOURCE, candidate, gallery_rgb, import_patch, workspace_members
from .satellite import SatelliteUnavailable
from .shapes import ShapeUnavailable,ShapeBusy

def handler_class(store=None,registry=None):
 if registry is None:registry=WorkspaceRegistry(store.project,store=store)
 class Handler(BaseHTTPRequestHandler):
  def bind_workspace(self):
   registry.refresh()
   query=parse_qs(urlsplit(self.path).query,keep_blank_values=True)
   ids=query.get('workspace')
   if ids is not None and len(ids)!=1:raise ValueError('每个请求只能指定一个工作区')
   self.workspace_id=ids[0] if ids else registry.default
   context=registry.context(self.workspace_id)
   self.store=context.store;self.shapes=context.shapes;self.satellite=context.satellite;self.water_models=context.water_models
  def log_message(self,*args):pass
  def respond(self,code,body,kind='application/json; charset=utf-8',headers=None):
   if isinstance(body,dict) or isinstance(body,list):body=json.dumps(body,ensure_ascii=False).encode()
   if isinstance(body,str):body=body.encode()
   self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
   for key,value in (headers or {}).items():self.send_header(key,str(value))
   self.end_headers();self.wfile.write(body)
  def payload(self):
   if self.headers.get('Content-Type','').split(';')[0]!='application/json':raise ValueError('只接受JSON请求')
   origin=self.headers.get('Origin')
   if origin and origin!='http://'+self.headers.get('Host',''):raise ValueError('拒绝跨来源写入')
   n=int(self.headers.get('Content-Length','0'))
   if not 0<n<4*1024*1024:raise ValueError('请求过大或为空')
   d=json.loads(self.rfile.read(n))
   if not isinstance(d,dict):raise ValueError('无效请求')
   return d
  def do_GET(self):
   try:
    u=urlsplit(self.path);parts=[unquote(p) for p in u.path.split('/') if p]
    if parts==['api','workspaces']:return self.respond(200,registry.listing())
    if u.path=='/gallery':
     root=(registry.project/SOURCE).parents[2]
     html=(root/'index.html').read_text()
     html=html.replace('<meta charset=', '<base href="/gallery-assets/"><meta charset=', 1)
     html=html.replace('</html>', '<script src="/gallery-workspaces.js"></script></html>', 1)
     return self.respond(200,html,'text/html; charset=utf-8')
    if u.path=='/gallery-workspaces.js':
     return self.respond(200,(Path(__file__).parent/'gallery_workspaces.js').read_bytes(),'text/javascript; charset=utf-8')
    if parts[:1]==['province-gallery']:
     root=(registry.project/'outputs').resolve()
     path=root.joinpath(*parts[1:]).resolve()
     direct={'eleven_provinces_cluster_gallery.html','eleven_provinces_visual_taxonomy.html','province_review_candidates.js'}
     if path.parent==root and path.name in direct:
      pass
     else:
      registry_file=registry.project/'config/gallery_candidate_sources.json'
      sources=json.loads(registry_file.read_text())
      folders={folder for v in sources.values() for folder in v.get('gallery_dirs',[])}
      if not path.is_relative_to(root) or path.relative_to(root).parts[0] not in folders or path.suffix.lower() not in {'.png','.jpg','.jpeg','.webp','.html','.md'}:
       return self.respond(404,dict(error='图册文件不存在'))
     if not path.is_file():
      return self.respond(404,dict(error='图册文件不存在'))
     return self.respond(200,path.read_bytes(),mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
    if parts[:1]==['gallery-assets']:
     root=(registry.project/SOURCE).parents[2].resolve()
     asset=root.joinpath(*parts[1:]).resolve()
     if not asset.is_relative_to(root) or asset.suffix.lower() not in {'.png','.jpg','.jpeg','.webp','.csv'} or not asset.is_file():
      return self.respond(404,dict(error='图册文件不存在'))
     return self.respond(200,asset.read_bytes(),mimetypes.guess_type(asset.name)[0] or 'application/octet-stream')
    if parts==['api','gallery-members']:
     self.bind_workspace()
     source=parse_qs(u.query).get('source',[''])[0]
     return self.respond(200,dict(patches=workspace_members(self.store,source)))
    if u.path=='/gallery-add':
     return self.respond(200,(Path(__file__).parent/'gallery_add.html').read_bytes(),'text/html; charset=utf-8')
    if parts==['api','gallery-patch']:
     query=parse_qs(u.query)
     row=candidate(registry.project,query.get('source',[''])[0],query.get('patch',[''])[0])
     return self.respond(200,dict(site=row['site_id'],date=row['product_date'],patch=row['patch_id']))
    self.bind_workspace()
    if u.path=='/':return self.respond(200,(Path(__file__).parent/'review.html').read_bytes(),'text/html; charset=utf-8')
    if parts==['api','selection-models']:return self.respond(200,dict(models=self.water_models.listing()))
    if parts==['api','shape-status']:return self.respond(200,self.shapes.status())
    if parts==['api','packets']:return self.respond(200,dict(packets=self.store.listing(),protocol=json.loads((self.store.root/'protocol.json').read_text()),workspace=registry.metadata(self.workspace_id)))
    if len(parts)==3 and parts[:2]==['api','packet']:
     pid=parts[2];packet=dict(self.store.packet(pid));arrays=self.store.arrays(pid)
     if 'capabilities' not in packet:
      gold=packet['scope']!='train';drafts=['human_empty'] if gold else [name for name,key in [('seed','seed'),('fixed050','original'),('adaptive','teacher')] if key in arrays]
      overlays=['none','human','reviewed']+[name for name,key in [('original','original'),('seed','seed'),('unknown','seed'),('baseline','baseline'),('teacher','teacher')] if key in arrays]
      if 'seed' in arrays and 'teacher' in arrays:overlays.append('disagreement')
      packet['capabilities']=dict(draft_sources=drafts,overlays=overlays,sources=['water','land','ignore']+([] if gold else [key for key in ['original','baseline','teacher'] if key in arrays]),manual_teacher_threshold='teacher_probability' in arrays)
     # Display capabilities follow actual prepared arrays, including evaluation packets.
     packet['capabilities']=dict(packet['capabilities'])
     packet['capabilities']['gallery_rgb']=gallery_rgb(registry.project,packet) is not None
     if packet['scope']!='train':
      packet['capabilities']['draft_sources']=['human_empty']+[name for name,key in [('original','original'),('seed','seed'),('adaptive','teacher')] if key in arrays]
      if 'teacher_probability' in arrays:packet['capabilities']['draft_sources'].append('fixed050')
      packet['capabilities']['manual_teacher_threshold']='teacher_probability' in arrays
     packet['capabilities']['overlays']=['none','human','reviewed']+[name for name,key in [('original','original'),('seed','seed'),('unknown','seed'),('baseline','baseline'),('teacher','teacher')] if key in arrays]
     if 'seed' in arrays and 'teacher' in arrays:packet['capabilities']['overlays'].append('disagreement')
     return self.respond(200,dict(packet=packet,state=self.store.state(pid)))
    return self.respond(404,dict(error='不存在的接口'))
   except KeyError as e:self.respond(404,dict(error=str(e)))
   except Exception as e:self.respond(400,dict(error=str(e)))
  def do_POST(self):
   try:
    parts=[unquote(p) for p in urlsplit(self.path).path.split('/') if p];body=self.payload()
    if parts==['api','gallery-import']:
     return self.respond(200,import_patch(registry,body.get('source'),body.get('patch'),body.get('workspace'),body.get('name')))
    self.bind_workspace()
    if len(parts)==3 and parts[:2]==['api','save']:return self.respond(200,self.store.save(parts[2],body))
    if parts==['api','export']:return self.respond(200,self.store.export(body.get('queue')))
    if len(parts)==3 and parts[:2]==['api','shape']:
     pid=parts[2];self.store.packet(pid)
     if body.get('model_id','sam2')!='sam2':return self.respond(200,self.water_models.propose(pid,body))
     return self.respond(200,self.shapes.propose(self.store.root/'packets'/pid/'rgb.png',self.store.arrays(pid)['valid'].astype(bool),body))
    if len(parts)==3 and parts[:2]==['api','preview']:
     pid=parts[2];packet=self.store.packet(pid);arrays=self.store.arrays(pid);base=body.get('base','rgb');overlay=body.get('overlay','human')
     if base not in {'rgb','rgb_gallery','nir','swir','satellite'}:raise ValueError('未知底图')
     if overlay not in {'none','human','baseline','teacher','original','seed','unknown','disagreement','reviewed'}:raise ValueError('未知图层')
     keys={'seed':['seed'],'unknown':['seed'],'original':['original'],'baseline':['baseline'],'teacher':['teacher'],'disagreement':['seed','teacher']}.get(overlay,[])
     if any(key not in arrays for key in keys):raise ValueError('当前工作区未准备该叠加图层')
     view=body['view'];x,y,w,h=[float(view[k]) for k in ['x','y','w','h']];ow,oh=int(view['ow']),int(view['oh'])
     if not all(math.isfinite(v) for v in [x,y,w,h]) or w<=0 or h<=0 or w>100000 or h>100000 or abs(x)>100000 or abs(y)>100000 or not 1<=ow<=1600 or not 1<=oh<=1600:raise ValueError('无效视图')
     box=(x,y,x+w,y+h)
     satellite_meta=None
     if base=='satellite':picture,satellite_meta=self.satellite.render(packet,view)
     else:
      base_path=gallery_rgb(registry.project,packet) if base=='rgb_gallery' else self.store.root/'packets'/pid/(base+'.png')
      if base_path is None:raise ValueError('当前图块没有图册优化 RGB')
      with Image.open(base_path) as source:
       if source.size!=(packet['width'],packet['height']):raise ValueError('底图与审核标签网格不一致')
       picture=source.convert('RGBA').transform((ow,oh),Image.Transform.EXTENT,box,Image.Resampling.BILINEAR,fillcolor=(255,255,255,255))
     valid=arrays['valid'].astype(bool)
     if satellite_meta:
      screen_valid=np.asarray(Image.fromarray(valid.astype('uint8')).transform((ow,oh),Image.Transform.EXTENT,box,Image.Resampling.NEAREST))>0
      clipped=np.array(picture);clipped[~screen_valid]=[255,255,255,255];picture=Image.fromarray(clipped)
     if overlay!='none':
      rgba=np.zeros((*valid.shape,4),'uint8')
      if overlay in {'human','reviewed'}:
       final,reviewed,_=self.store.preview(pid,body.get('ops',[]),body.get('draft_source'),body.get('manual_threshold'))
       draft_source=body.get('draft_source') or self.store.state(pid)['draft_source'];show_ignore=draft_source!='seed'
       if overlay=='reviewed':rgba[reviewed&valid]=[30,220,70,160]
       else:
        if packet['scope']=='train' or draft_source!='human_empty':
         rgba[valid&(final==1)]=[0,225,245,180]
         if show_ignore:rgba[valid&(final==255)]=[255,160,0,120]
        else:rgba[reviewed&valid&(final==1)]=[0,225,245,180];rgba[reviewed&valid&(final==0)]=[80,210,80,110]
        if packet['scope']!='train':rgba[reviewed&valid&(final==0)]=[80,210,80,110]
        if show_ignore:rgba[reviewed&valid&(final==255)]=[255,160,0,160]
      elif overlay=='seed':rgba[valid&(arrays['seed']==1)]=[20,100,255,180]
      elif overlay=='unknown':rgba[valid&(arrays['seed']==255)]=[255,160,0,150]
      elif overlay=='disagreement':
       seed_water=arrays['seed']==1;teacher_water=arrays['teacher']==1
       rgba[valid&seed_water&~teacher_water]=[255,0,130,190]
       rgba[valid&teacher_water&~seed_water]=[255,200,0,190]
      else:
       mask=arrays[overlay]==1;rgba[valid&mask]=[0,225,245,180]
      layer=Image.fromarray(rgba).transform((ow,oh),Image.Transform.EXTENT,box,Image.Resampling.NEAREST);picture=Image.alpha_composite(picture,layer)
     if satellite_meta and overlay!='none':
      boundary=screen_valid&~binary_erosion(screen_valid,border_value=1);edge=np.zeros((oh,ow,4),'uint8');edge[boundary]=[255,210,0,220];picture=Image.alpha_composite(picture,Image.fromarray(edge))
     buffer=io.BytesIO();picture.convert('RGB').save(buffer,format='PNG',compress_level=1);return self.respond(200,buffer.getvalue(),'image/png',headers={'X-Basemap-Provider':satellite_meta['provider'],'X-Satellite-Zoom':satellite_meta['zoom'],'X-Satellite-Missing-Tiles':satellite_meta['missing_tiles']} if satellite_meta else None)
    return self.respond(404,dict(error='不存在的接口'))
   except ShapeBusy as e:self.respond(429,dict(error=str(e)))
   except ShapeUnavailable as e:self.respond(503,dict(error=str(e)))
   except SatelliteUnavailable as e:self.respond(502,dict(error=str(e)))
   except RevisionConflict as e:self.respond(409,dict(error=str(e)))
   except KeyError as e:self.respond(404,dict(error=str(e)))
   except (ValueError,TypeError) as e:self.respond(400,dict(error=str(e)))
   except Exception as e:
    import traceback;traceback.print_exc();self.respond(500,dict(error=str(e)))
 return Handler

def main():
 parser=argparse.ArgumentParser();source=parser.add_mutually_exclusive_group();source.add_argument('--root',type=Path);source.add_argument('--workspaces',type=Path);parser.add_argument('--port',type=int,default=18769);args=parser.parse_args();project=Path(__file__).resolve().parents[3]
 if args.root:registry=WorkspaceRegistry(project,store=ReviewStore(args.root,project))
 else:registry=WorkspaceRegistry(project,args.workspaces or project/'config/review_workspaces.json')
 server=ThreadingHTTPServer(('127.0.0.1',args.port),handler_class(registry=registry));print(f'Water review: http://127.0.0.1:{args.port}',flush=True)
 try:server.serve_forever()
 except KeyboardInterrupt:pass
 finally:server.server_close()
if __name__=='__main__':main()
