"""Algebra and data checks. Run after generating the two native libraries."""
from original import get
from large import lib,simulate,world
from btplan.model import firth, Info
from btplan.followup import ranks
from btplan.simulation import generate,Environment
import csv, json, itertools, ctypes as ct
from collections import Counter
from pathlib import Path
import numpy as np
from math import comb
from itertools import combinations
ROOT=Path(__file__).resolve().parents[1]
def check_completions():
    count=0
    for m in (3,4,5,6):
        e=list(combinations(range(m),2))
        for q in range(1,min(6,len(e))+1):
            possible=set()
            for ix in combinations(range(len(e)),q):
                d=Counter(i for j in ix for i in e[j])
                if all(2*q//m<=d[i]<=(2*q+m-1)//m for i in range(m)):
                    for x in range(q+1):possible.update(combinations(ix,x))
            for k in range(0,q+1):
                for ix in combinations(range(len(e)),k):
                    a=[0]*m
                    for z in ix:
                        i,j=e[z];a[i]|=1<<j;a[j]|=1<<i
                    aa=(ct.c_uint64*m)(*a)
                    val=get().check_possible(m,q,k,ct.cast(aa,ct.c_void_p))
                    assert bool(val)==(ix in possible),(m,q,k,ix,val)
                    count+=1
    print('Exact feasible-prefix checks',count)
def check_matrices():
    errs=[]; gap=[]
    for r in (100,101,102):
        beta,eq,ans,seeds,order=world('factor',r)
        a=(1,1,1,0,5,0,0,100,6)
        W,out,est=simulate(a,eq[0],ans,seeds)
        assert out[1]>0
        gap.append(np.max(abs(firth(W,tol=1e-10)-est[:50])))
        iv=Info.build(W+W.T,est[:50]);coords=np.ascontiguousarray(iv.sigma)
        edges=list(combinations(range(5),2))
        for k in range(1,7):
            for ix in combinations(range(10),k):
                for c in [0,1]:
                    ref=iv.gain([edges[j] for j in ix],('A','D')[c])
                    got=lib().check_gain(c,sum(1<<j for j in ix),est.ctypes.data,coords.ctypes.data)
                    errs.append(abs(got-ref))
    print('Gain checks and maximum absolute difference',len(errs),max(errs))
    print('Cross-check of centered Firth estimates',len(gap),max(gap))
    assert max(errs)<1.e-11 and max(gap)<1.e-8
def check_small():
    from small import BASE,SEED
    for r in range(512):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,91,r]).spawn(2)[0])
        sets=set(int(i) for t in range(10) for i in rng.choice(10,5,replace=False))
        if len(sets)<10:print('Absent alternatives in small experiment (IDs start at 1)',r,{i+1 for i in set(range(10))-sets})
def check_data():
    specs={'small':(512,17),'factor':(256,34),'original':(256,3),'budget':(256,9),'equal':(256,9),
           'surface':(256,9),'switch':(256,12),'verify':(256,None)}
    out=[]
    for kind,(blocks,arms) in specs.items():
        if kind=='verify':
            from large import designs
            arms=len(designs(kind))
        if kind=='small':
            from small import DESIGN
            design=DESIGN+[(0,1,1,2)]
            labels=['S','L','U','C']
        elif kind in ('original','equal'):
            from original import designs as get_design
            design=get_design(kind);labels=['C','people','M']
        else:
            from large import designs as get_design
            design=get_design(kind);labels=['S','L','U','C','b','h','gamma','people','M']
        assert len(set(design))==arms
        questions=0
        seen=set();problems=Counter();missing=set();maxgrad=0.;count=0;valid=0;cuts=set()
        with (ROOT/'data'/(kind+'.csv')).open() as f:
            for z in csv.DictReader(f):
                block=int(z['block']);order=int(z['order']);count+=1
                assert block in range(blocks) and 1<=order<=arms and (block,order) not in seen
                seen.add((block,order))
                idx=tuple(z.get(k) for k in ['S','L','U','C','b','h','gamma','people','M'])
                assert (block,idx) not in cuts
                cuts.add((block,idx))
                assert tuple(float(z[k]) for k in labels) in design
                questions+=int(z['comparisons'])
                if kind in ('budget','factor','switch','surface','verify'):assert int(z['comparisons'])==600
                if kind=='equal':assert int(z['comparisons'])==3000
                if kind=='small':assert int(z['comparisons'])==60
                if kind=='original':assert 0<int(z['comparisons'])<=3000
                problems[z['status']]+=1
                if z['status']!='ok':
                    missing.add(block)
                    if kind!='small':assert int(z['unseen'])>0
                    else:assert block==106
                    assert z['mae']=='' and z['status']=='disconnected'
                    continue
                valid+=1
                if 'score_max' in z:maxgrad=max(maxgrad,float(z['score_max']))
                beta=np.asarray(json.loads(z['beta']));fit=np.asarray(json.loads(z['estimate']))
                n=beta.size;K=3 if n==10 else 10
                assert abs(fit.sum())<1.e-7
                assert abs(float(z['mse'])-np.mean((fit-beta)**2))<1.e-12
                if n==10:fit=fit.round(9)
                def ranking(x):
                    return 1+(x[:,None]<x).sum(1)+((x[:,None]==x).sum(1)-1)/2
                loss=abs(ranking(beta)-ranking(fit))
                inferred=set(np.argsort(-fit,kind='stable')[:K])
                truth=set(np.argsort(-beta,kind='stable')[:K])
                assert abs(float(z['mae'])-loss.mean())<1.e-12 and float(z['overlap'])==len(inferred&truth)/K
                if kind in ('budget','factor','switch','surface','verify'):assert int(z['comparisons'])==600
                if kind=='equal':assert int(z['comparisons'])==3000
        assert count==blocks*arms and len(seen)==len(cuts)==count
        print(kind,count,valid,dict(problems),'complete blocks',blocks-len(missing),'max score',maxgrad)
        out.append(dict(experiment=kind,blocks=blocks,conditions=arms,planned=blocks*arms,executed=count,valid=valid,complete=blocks-len(missing),comparisons=questions,max_score=maxgrad if kind!='small' else ''))
    with (ROOT/'results'/'audit.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print('Total surveys',sum(s['executed'] for s in out))
    print('Total comparisons including all conditions',sum(s['comparisons'] for s in out))
if __name__=='__main__':
    import sys
    if '--data' not in sys.argv:check_completions();check_matrices();check_small()
    if '--methods' not in sys.argv:check_data()
