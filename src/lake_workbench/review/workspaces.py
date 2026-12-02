"""Explicit local review workspace registry; every request keeps its own scope."""
from __future__ import annotations
import argparse
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace

from .core import ReviewStore,atomic_json
from .satellite import SatelliteBasemap
from .shapes import ShapeSelector
from .water_selection import WaterModelSelector


class WorkspaceRegistry:
    def __init__(self,project,config=None,store=None):
        self.project=Path(project).resolve();self.config=Path(config).resolve() if config else None
        self.shapes=ShapeSelector(self.project);self.lock=threading.RLock();self.contexts={};self.signature=None
        if store is not None:
            self.default='default';self.entries={'default':dict(id='default',label=store.root.name,root=str(store.root))}
            self.contexts['default']=self._context(store,self.entries['default'])
        else:self.refresh()

    def _context(self,store,entry):
        return SimpleNamespace(store=store,entry=entry,shapes=self.shapes,
            satellite=SatelliteBasemap(store.root/'cache/satellite_esri'),
            water_models=WaterModelSelector(store,lock=self.shapes.lock))

    def refresh(self):
        if self.config is None:return
        stat=self.config.stat();signature=(stat.st_mtime_ns,stat.st_size)
        with self.lock:
            if signature==self.signature:return
            document=json.loads(self.config.read_text());entries={};roots=set()
            for item in document['workspaces']:
                item=dict(item);wid=item['id']
                if not isinstance(wid,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',wid) or wid in entries:raise ValueError('审核工作区ID无效或重复')
                root=Path(item['root']);root=(self.project/root).resolve() if not root.is_absolute() else root.resolve()
                if root in roots:raise ValueError('两个审核工作区不能指向同一个目录')
                for name in ['protocol.json','packets.json']:
                    if not (root/name).is_file():raise ValueError(f'工作区 {wid} 尚未准备好：缺少{name}')
                roots.add(root);item['root']=str(root);item.setdefault('label',wid);entries[wid]=item
            default=document.get('default_workspace')
            if default not in entries:raise ValueError('默认审核工作区未登记')
            self.entries=entries;self.default=default;self.signature=signature
            self.contexts={wid:ctx for wid,ctx in self.contexts.items() if wid in entries and ctx.store.root==Path(entries[wid]['root'])}
            for wid,ctx in self.contexts.items():ctx.entry=entries[wid]

    def context(self,wid=None):
        self.refresh();wid=self.default if wid is None else wid
        with self.lock:
            if wid not in self.entries:raise KeyError('未登记的审核工作区')
            if wid not in self.contexts:
                entry=self.entries[wid];self.contexts[wid]=self._context(ReviewStore(entry['root'],self.project),entry)
            return self.contexts[wid]

    def listing(self):
        self.refresh()
        return dict(default_workspace=self.default,workspaces=[dict(id=e['id'],label=e['label'],province=e.get('province','')) for e in self.entries.values()])

    def metadata(self,wid=None):
        ctx=self.context(wid);protocol=json.loads((ctx.store.root/'protocol.json').read_text());ui=dict(protocol.get('ui',{}))
        wid=next(key for key,value in self.contexts.items() if value is ctx)
        # A registered label overrides the folder name; legacy --root can use protocol.ui.
        name=ctx.entry.get('label')
        if self.config is None:name=ui.get('name',name)
        ui['name']=name or '遥感水体审核';ui.setdefault('province',ctx.entry.get('province',''))
        queues=ui.get('queues') or [dict(id='active',label='分歧审核'),dict(id='random',label='随机对照'),dict(id='evaluation',label='独立评测')]
        packets=ctx.store.packets()
        if any('gallery' in p['groups'] for p in packets):
            queues = [*queues, dict(id='gallery', label='图册选入')]
        ui['queues']=[dict(q,count=sum(q['id'] in p['groups'] for p in packets)) for q in queues]
        return dict(id=wid,label=ui['name'],ui=ui)


def main():
    parser=argparse.ArgumentParser(description='登记已准备好的人工审核工作区，不生成标签或启动训练')
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[3]);parser.add_argument('--config',type=Path,default=Path('config/review_workspaces.json'))
    sub=parser.add_subparsers(dest='command',required=True);sub.add_parser('list')
    add=sub.add_parser('add');add.add_argument('--id',required=True);add.add_argument('--label',required=True);add.add_argument('--root',type=Path,required=True);add.add_argument('--province',default='')
    args=parser.parse_args();project=args.project.resolve();config=args.config if args.config.is_absolute() else project/args.config
    if args.command=='list':print(json.dumps(WorkspaceRegistry(project,config).listing(),ensure_ascii=False,indent=2));return
    document=json.loads(config.read_text()) if config.exists() else dict(version=1,default_workspace=args.id,workspaces=[])
    if any(e['id']==args.id for e in document['workspaces']):raise ValueError('工作区ID已存在，不覆盖已登记工作区')
    root=args.root if args.root.is_absolute() else project/args.root;root=root.resolve()
    try:root_string=str(root.relative_to(project))
    except ValueError:root_string=str(root)
    document['workspaces'].append(dict(id=args.id,label=args.label,province=args.province,root=root_string))
    # Validate before publishing; no label directories or source data are changed.
    candidate=config.with_name(config.name+'.validate.tmp');candidate.parent.mkdir(parents=True,exist_ok=True)
    try:
        atomic_json(candidate,document);WorkspaceRegistry(project,candidate);atomic_json(config,document)
    finally:candidate.unlink(missing_ok=True)
    print(f'已登记 {args.label}；刷新审核页即可切换。')

if __name__=='__main__':main()
