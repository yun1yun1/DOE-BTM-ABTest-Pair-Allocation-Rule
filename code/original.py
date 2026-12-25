"""Scale check at 50 items, 100 respondents and up to 30 questions."""
import large as base
from large import *
import ctypes as ct
ROOT=Path(__file__).resolve().parent
def compile_original():
    tools=['g++','-std=c++17','-O3','-fPIC','-shared',str(ROOT/'original.cpp'),'-o',str(ROOT/'liboriginal.so')]
    libs=list((Path(scipy.__file__).resolve().parent.parent/'scipy.libs').glob('libscipy_openblas-*.so'))
    if libs:tools+=['-DSCIPY',str(libs[0]),'-Wl,-rpath,'+str(libs[0].parent)]
    else:tools+=['-llapack','-lblas']
    subprocess.run(tools,check=True)
@lru_cache(None)
def get():
    f=ct.CDLL(str(ROOT/'liboriginal.so'))
    f.original.argtypes=[ct.c_int]*3+[ct.c_void_p]*6
    f.original.restype=ct.c_int
    f.check_possible.argtypes=[ct.c_int]*3+[ct.c_void_p]
    f.check_possible.restype=ct.c_int
    return f
def designs(kind):
    if kind=='original':return [(c,100,30) for c in (0,1,2)]
    if kind=='equal':return [(c,k,m) for c in (0,1,2) for k,m in [(100,30),(150,20),(300,10)]]
    raise ValueError(kind)
def one(arg):
    kind,r=arg
    a,t,e,x,z,o=map(np.random.default_rng,np.random.SeedSequence([{'original':125007,'equal':125008}[kind],r]).spawn(6))
    beta=truth(Environment(),a)
    nmax=max(k for c,k,m in designs(kind))
    p=expit(beta[:,None]-beta)
    ans=np.ascontiguousarray(x.random((nmax,N,N))<p,dtype=np.uint8)
    seeds=z.integers(1,2**63-1,nmax,dtype=np.uint64)
    v=e.random((nmax,N))
    if kind=='original':
        logs=-1.5+.5*t.standard_normal(nmax)
        sets=np.ascontiguousarray(v<-np.expm1(-np.exp(logs[:,None])),dtype=np.uint8)
    else:
        sets=np.zeros((nmax,N),dtype=np.uint8)
        np.put_along_axis(sets,np.argsort(v,axis=1)[:,:11],1,axis=1)
    arms=designs(kind);o.shuffle(arms);rows=[]
    for i,(c,k,m) in enumerate(arms):
        W=np.zeros((N,N),dtype=np.int32)
        out=np.zeros(7,dtype=np.int64)
        fit=np.zeros(N+1)
        status=get().original(k,m,c,*[arr.ctypes.data for arr in (sets,ans,seeds,W,out,fit)])
        if status:raise RuntimeError((status,r,c,k,m))
        total,conn,fits,evals,checks,full,integral=out
        sizes=sets[:k].sum(axis=1).astype(int)
        assert W.sum()==total==np.minimum(m,sizes*(sizes-1)//2).sum()
        assert not W.diagonal().any() and (conn>=0)==connected(W+W.T)
        rec=dict(block=r,order=i+1,C=c,people=k,M=m,status='ok' if conn>=0 else 'disconnected',
            comparisons=total,connect=conn,switch=conn,stage2=total-conn if conn>=0 else 0,
            updates=total,fits=fits,evaluations=evals,checks=checks,all_pairs=full,integral=integral,
            unseen=int((sets[:k].sum(axis=0)==0).sum()),mean_size=sizes.mean(),
            mse=None,mae=None,rmse=None,overlap=None,top_mae=None,score_max=fit[N],estimate=None,
            beta=json.dumps(beta.tolist()))
        if conn>=0:
            estimate=fit[:N]
            fun,free=penalty_score(W)
            check=np.abs(fun(estimate[free]-estimate[-1])[1]).max()
            assert check<1.1e-9 and fit[N]<=1.e-9 and abs(estimate.sum())<1.e-10
            rec['mse']=float(np.mean((estimate-beta)**2));rec.update(ranks(beta,estimate,10))
            rec['estimate']=json.dumps(estimate.tolist())
        rows.append(rec)
    return rows
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('experiments',nargs='+')
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--folder',type=Path,default=ROOT.parent/'data')
    parser.add_argument('--use-built',action='store_true')
    args=parser.parse_args()
    if not args.use_built:compile_original()
    base.one=one
    base.designs=designs
    for experiment in args.experiments:
        kind,blocks=experiment.split(':')
        base.run(kind,int(blocks),args.workers,args.folder)
