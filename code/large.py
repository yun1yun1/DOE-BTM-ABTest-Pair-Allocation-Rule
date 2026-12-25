"""Fifty items, five eligible per respondent, enumerating every legal action."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import argparse, ctypes as ct, json, csv, subprocess, time, sys
from itertools import product
from functools import lru_cache
from multiprocessing import Pool
import numpy as np
import scipy
from scipy.special import expit
from btplan.simulation import Environment,truth
from btplan.model import connected,penalty_score
from btplan.followup import ranks
ROOT=Path(__file__).resolve().parent
LIB=ROOT/'exact.so'
N=50
SEEDS={'factor':125001,'budget':125002,'switch':125003,'surface':125004,'verify':125005,'test':125006}
def compile_library():
    tools=['g++','-std=c++17','-O3','-fPIC','-shared',str(ROOT/'exact.cpp'),'-o',str(LIB)]
    libs=list((Path(scipy.__file__).resolve().parent.parent/'scipy.libs').glob('libscipy_openblas-*.so'))
    if libs:tools+=['-DSCIPY',str(libs[0]),'-Wl,-rpath,'+str(libs[0].parent)]
    else:tools+=['-llapack','-lblas']
    subprocess.run(tools,check=True)
@lru_cache(None)
def lib():
    so=ct.CDLL(str(LIB))
    so.survey.argtypes=[ct.c_int]*8+[ct.c_void_p]*6
    so.survey.restype=ct.c_int
    so.check_gain.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    so.check_gain.restype=ct.c_double
    return so
def designs(kind):
    # s, l, u, c, batch, minimum exposure, gamma, people, number of pairs
    if kind=='factor':
        return [(*arm,b,0,0,100,6) for arm in product(range(2),repeat=4) for b in (1,5)]+[(0,1,1,2,b,0,0,100,6) for b in (1,5)]
    if kind=='budget':
        return [(0,1,1,c,1,0,0,k,m) for k,m in [(100,6),(150,4),(300,2)] for c in (0,1,2)]
    if kind=='switch':
        return [(0,1,1,0,1,h,g,100,6) for g,h in product((0,.5,1),(0,5,10,15))]
    if kind=='surface':
        return [(0,1,1,0,b,h,0,100,6) for b,h in product((1,3,5),(5,10,15))]
    if kind=='verify':
        selected=json.loads((ROOT.parent/'results'/'chosen.json').read_text())
        return [(0,1,1,0,b,h,0,100,6) for b,h in dict.fromkeys([tuple(selected),(1,0),(5,0),(1,5),(5,15)])]
    if kind=='test':return designs('factor')+designs('switch')+designs('budget')
    raise ValueError(kind)
def world(kind,r):
    a,e,x,z,o=map(np.random.default_rng,np.random.SeedSequence([SEEDS[kind],r]).spawn(5))
    nmax=max(v[7] for v in designs(kind))
    beta=truth(Environment(),a)
    P=expit(beta[:,None]-beta)
    ans=np.ascontiguousarray(x.random((nmax,N,N))<P,dtype=np.uint8)
    seeds=z.integers(1,2**63-1,nmax,dtype=np.uint64)
    keys=e.exponential(size=(nmax,N))
    matrices={}
    for g in {row[6] for row in designs(kind)}:
        times=keys*np.exp(-g*beta)
        matrices[g]=np.ascontiguousarray(np.sort(np.argsort(times,axis=1)[:,:5],axis=1),dtype=np.int32)
    return beta,matrices,ans,seeds,o
def simulate(arm,E,ans,seeds):
    s,l,u,c,b,h,g,k,m=arm
    W=np.zeros((N,N),dtype=np.int32)
    out=np.zeros(7,dtype=np.int64)
    fit=np.zeros(N+1)
    assert E.shape==(k,5) and E.dtype==np.int32 and E.flags.c_contiguous
    assert np.all(np.diff(E,axis=1)>0) and E.min()>=0 and E.max()<N
    assert ans.shape[0]>=k and ans.dtype==np.uint8 and len(seeds)>=k
    status=lib().survey(k,m,s,l,u,c,b,h,*[x.ctypes.data for x in (E,ans,seeds,W,out,fit)])
    if status:raise RuntimeError((status,arm))
    return W,out,fit
def one(arg):
    kind,r=arg
    beta,matrices,ans,seeds,order=world(kind,r)
    arms=designs(kind)
    order.shuffle(arms);rows=[]
    for i,arm in enumerate(arms):
        s,l,u,c,b,h,g,k,m=arm
        E=matrices[g][:k]
        try: W,out,fit=simulate(arm,E,ans,seeds)
        except Exception as error: raise ValueError((kind,r,arm)) from error
        total,conn,sw,updates,fits,evals,choices=out
        assert total==k*m==W.sum() and not W.diagonal().any()
        assert (conn>=0)==connected(W+W.T)
        missing=int(np.sum(np.bincount(E.ravel(),minlength=N)==0))
        rec=dict(block=r,order=i+1,S=s,L=l,U=u,C=c,b=b,h=h,gamma=g,people=k,M=m,status='ok' if conn>=0 else 'disconnected',
             comparisons=total,connect=conn,switch=sw,stage2=total-sw if sw>=0 else 0,
             updates=updates,fits=fits,evaluations=evals,feasible=choices,unseen=missing,
             mse=None,mae=None,rmse=None,overlap=None,top_mae=None,score_max=fit[N],estimate=None,
             beta=json.dumps(beta.tolist()))
        if conn>=0:
            estimate=fit[:N]
            fun,free=penalty_score(W)
            check=np.abs(fun(estimate[free]-estimate[-1])[1]).max()
            assert check<1.1e-9 and fit[N]<=1.e-9 and abs(estimate.sum())<1.e-10
            rec['mse']=float(np.mean((estimate-beta)**2))
            rec.update(ranks(beta,estimate,10))
            rec['estimate']=json.dumps(estimate.tolist())
        rows.append(rec)
    return rows
def run(kind,blocks,workers,folder):
    folder.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    path=folder/(kind+'.csv')
    expected=len(designs(kind))
    done=0
    if path.exists():
        with path.open() as stream:
            for j,z in enumerate(csv.DictReader(stream)):
                assert int(z['block'])==j//expected and int(z['order'])==j%expected+1
                done=j+1
        assert done%expected==0
        done//=expected
        if done==blocks:return
        if not 0<=done<blocks:raise ValueError('check previous run')
    with path.open('a',newline='') as f, Pool(workers) as pool:
        for i,rows in enumerate(pool.imap(one,[(kind,r) for r in range(done,blocks)])):
            if i==0:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                if not done: writer.writeheader()
            writer.writerows(rows)
            f.flush()
            if i==0 or (i+1)%8==0 or i+1==blocks: print(kind,i+1,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('experiments',nargs='+',help='name:number of blocks')
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--folder',type=Path,default=ROOT.parent/'data')
    parser.add_argument('--use-built',action='store_true')
    args=parser.parse_args()
    if not args.use_built: compile_library()
    for experiment in args.experiments:
        kind,blocks=experiment.split(':')
        run(kind,int(blocks),args.workers,args.folder)
