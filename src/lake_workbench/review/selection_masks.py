"""Self-contained native-pixel selections; no external cache needed for label replay."""
import numpy as np

def encode_selection(mask,bounds):
 flat=np.asarray(mask,dtype=bool).ravel();edges=np.flatnonzero(np.diff(np.r_[False,flat,False].astype('int8')))
 return dict(bounds=list(map(int,bounds)),runs=np.column_stack([edges[::2],edges[1::2]-edges[::2]]).tolist())

def decode_selection(selection,image_shape):
 if not isinstance(selection,dict):raise ValueError('选区格式无效')
 bounds=selection.get('bounds');runs=selection.get('runs')
 if not isinstance(bounds,list) or len(bounds)!=4 or any(type(v) is not int for v in bounds):raise ValueError('选区范围无效')
 x,y,w,h=bounds;ih,iw=image_shape
 if x<0 or y<0 or w<1 or h<1 or x+w>iw or y+h>ih or max(w,h)>2048:raise ValueError('选区范围超出影像或过大')
 if not isinstance(runs,list) or not 1<=len(runs)<=100000:raise ValueError('选区内容为空或过大')
 flat=np.zeros(w*h,bool);end=0
 for run in runs:
  if not isinstance(run,list) or len(run)!=2 or any(type(v) is not int for v in run):raise ValueError('选区编码无效')
  start,length=run
  if start<end or length<=0 or start+length>w*h:raise ValueError('选区编码越界或重叠')
  flat[start:start+length]=True;end=start+length
 return (x,y,w,h),flat.reshape(h,w)
