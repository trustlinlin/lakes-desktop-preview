"""Whole-component spatial holdouts on mixed-UTM Patch manifests."""
from __future__ import annotations

import math
import random
from collections import defaultdict

import numpy as np
from pyproj import CRS, Transformer
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack
from shapely import segmentize
from shapely.geometry import box
from shapely.ops import transform
from shapely.strtree import STRtree


def projected_footprints(rows, target_crs='EPSG:32648'):
    target=CRS.from_user_input(target_crs)
    if not target.is_projected or target.axis_info[0].unit_name!='metre':
        raise ValueError('Common footprint CRS must use projected metres')
    transformers={};geometries=[]
    for row in rows:
        source=CRS.from_user_input(row['crs'])
        if not source.is_projected or source.axis_info[0].unit_name!='metre':
            raise ValueError('Source Patch footprints must use projected metres')
        coordinates=[float(row[k]) for k in ['bounds_left','bounds_bottom','bounds_right','bounds_top']]
        if not all(math.isfinite(v) for v in coordinates) or coordinates[0]>=coordinates[2] or coordinates[1]>=coordinates[3]:
            raise ValueError(f"Invalid footprint: {row.get('patch_id')}")
        geometry=box(*coordinates)
        if source!=target:
            key=source.to_string()
            if key not in transformers:transformers[key]=Transformer.from_crs(source,target,always_xy=True)
            transformer=transformers[key]
            # Transform the boundary itself, rather than its enclosing rectangle.
            geometry=transform(transformer.transform,segmentize(geometry,128.))
        if not geometry.is_valid or not all(math.isfinite(v) for v in geometry.bounds):
            raise ValueError(f"Invalid projected footprint: {row.get('patch_id')}")
        geometries.append(geometry)
    return geometries


def overlap_groups(rows, geometries):
    sites=sorted({row['site_id'] for row in rows});parent={site:site for site in sites}
    def find(site):
        while parent[site]!=site:
            parent[site]=parent[parent[site]];site=parent[site]
        return site
    tree=STRtree(geometries);edges=set();pair_count=0
    for i,geometry in enumerate(geometries):
        for j in tree.query(geometry):
            j=int(j)
            if j<=i or rows[i]['site_id']==rows[j]['site_id']:continue
            if geometry.intersection(geometries[j]).area<=0:continue
            a,b=rows[i]['site_id'],rows[j]['site_id']
            edges.add(tuple(sorted((a,b))));pair_count+=1;parent[find(b)]=find(a)
    members=defaultdict(list)
    for site in sites:members[find(site)].append(site)
    groups=sorted(members.values(),key=lambda group:min(group))
    site_groups={site:f'geo_{i:03d}' for i,group in enumerate(groups,1) for site in group}
    return site_groups,groups,sorted(edges),pair_count


def maximize_training(group_sizes, validation_fraction=.1, test_fraction=.2, seed=42):
    """Maximize train Patches subject to minimum holdout counts and intact groups."""
    if validation_fraction<=0 or test_fraction<=0 or validation_fraction+test_fraction>=1:
        raise ValueError('Both holdouts must be positive and sum to less than one')
    names=sorted(group_sizes);n=len(names)
    if n<3:raise ValueError('At least three independent spatial groups are required')
    counts=np.array([group_sizes[name] for name in names],dtype=float);total=int(counts.sum())
    validation_min=math.ceil(total*validation_fraction-1e-9);test_min=math.ceil(total*test_fraction-1e-9)
    # Two binary indicators per group: validation and test. Unassigned means train.
    constraints=vstack([hstack([eye(n),eye(n)]),
        csr_matrix(np.r_[counts,np.zeros(n)][None]),csr_matrix(np.r_[np.zeros(n),counts][None]),
        csr_matrix(np.r_[counts,counts][None])],format='csc')
    lower=np.r_[np.zeros(n),validation_min,test_min,0]
    upper=np.r_[np.ones(n),np.inf,np.inf,total-1]
    rng=random.Random(seed)
    # Combined tie-breaking cost is <0.5, so even one training Patch takes priority.
    objective=np.r_[counts,counts]+np.array([rng.random()/(4*n) for _ in range(2*n)])
    solution=milp(objective,integrality=np.ones(2*n),bounds=Bounds(0,1),
        constraints=LinearConstraint(constraints,lower,upper),options={'time_limit':60.,'mip_rel_gap':0.})
    if solution.x is None:raise ValueError(f'Cannot allocate spatial holdouts: {solution.message}')
    allocation={name:'validation' if solution.x[i]>.5 else 'test' if solution.x[n+i]>.5 else 'train' for i,name in enumerate(names)}
    actual={split:sum(group_sizes[g] for g in names if allocation[g]==split) for split in ['train','validation','test']}
    assert actual['validation']>=validation_min and actual['test']>=test_min and actual['train']>0
    upper_bound=total-validation_min-test_min
    optimal=actual['train']==upper_bound or solution.status==0
    if not optimal:raise RuntimeError('Holdout allocation is feasible but maximum training count has not been certified')
    return allocation,dict(total=total,counts=actual,validation_min=validation_min,test_min=test_min,
        training_upper_bound=upper_bound,maximum_training_certified=True,solver_status=int(solution.status),seed=seed)


def crossing_overlaps(rows, geometries, splits):
    """Independently check all Patch pairs crossing split boundaries."""
    tree=STRtree(geometries);counts={'train_validation':0,'train_test':0,'validation_test':0}
    for i,geometry in enumerate(geometries):
        for j in tree.query(geometry):
            j=int(j)
            if j<=i or splits[i]==splits[j]:continue
            if geometry.intersection(geometries[j]).area>0:
                key=next(k for k in counts if set(k.split('_'))=={splits[i],splits[j]})
                counts[key]+=1
    return counts


def balance_spatial_coverage(group_sizes, group_strata, optimum, seed=42):
    """Among max-train splits, balance source-UTM coverage without using labels."""
    names=sorted(group_sizes)
    random.Random(seed).shuffle(names)
    n=len(names);strata=sorted({s for v in group_strata.values() for s in v})
    counts=np.array([group_sizes[g] for g in names],dtype=float)
    k=len(strata)*2;slack_zero=csr_matrix((n,k))
    matrix=[hstack([eye(n),eye(n),slack_zero]),
        csr_matrix(np.r_[counts,np.zeros(n+k)][None]),
        csr_matrix(np.r_[np.zeros(n),counts,np.zeros(k)][None])]
    lower=[*np.zeros(n),optimum['counts']['validation'],optimum['counts']['test']]
    upper=[*np.ones(n),optimum['counts']['validation'],optimum['counts']['test']]
    targets={};index=0
    for split,offset in [('validation',0),('test',n)]:
        targets[split]={}
        for stratum in strata:
            vector=np.zeros(2*n+k)
            vector[offset:offset+n]=[group_strata[g].get(stratum,0) for g in names]
            target=float(vector[:2*n].sum())*optimum['counts'][split]/optimum['total']
            targets[split][stratum]=target
            for sign in [1,-1]:
                row=vector*sign;row[2*n+index]=-1
                matrix.append(csr_matrix(row[None]));lower.append(-np.inf);upper.append(sign*target)
            index+=1
    # Keep the objective on coverage alone. Tiny random tie costs make proving
    # optimality expensive for equivalent allocations; seeded variable order
    # provides reproducibility without a second optimization objective.
    objective=np.r_[np.zeros(2*n),np.ones(k)]
    solution=milp(objective,integrality=np.r_[np.ones(2*n),np.zeros(k)],
        bounds=Bounds(np.zeros(2*n+k),np.r_[np.ones(2*n),np.full(k,np.inf)]),
        constraints=LinearConstraint(vstack(matrix,format='csc'),lower,upper),options={'time_limit':60.,'mip_rel_gap':0.})
    if solution.x is None or solution.status!=0:raise RuntimeError(f'Spatial coverage allocation did not finish: {solution.message}')
    allocation={name:'validation' if solution.x[i]>.5 else 'test' if solution.x[n+i]>.5 else 'train' for i,name in enumerate(names)}
    actual={split:{s:sum(group_strata[g].get(s,0) for g in names if allocation[g]==split) for s in strata} for split in ['train','validation','test']}
    assert sum(group_sizes[g] for g in names if allocation[g]=='train')==optimum['counts']['train']
    return allocation,dict(method=f'Keep optimal Patch counts; minimize source-UTM count deviations; seed{seed} variable order. No labels or model scores.',
        targets=targets,actual=actual,solver_status=int(solution.status))
