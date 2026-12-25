"""Rebuild the sufficient statistics for every close pair and verify symmetry."""
from small import *
def verify():
    data=[]
    with (DATA/'small.csv').open() as f:
        for z in csv.DictReader(f):
            if z['status']!='ok':continue
            y=np.asarray(json.loads(z['estimate']))
            ix=y.argsort()
            for i,j in zip(ix,ix[1:]):
                if y[j]-y[i]>1e-8:continue
                r=int(z['block'])
                rng,order=map(np.random.default_rng,np.random.SeedSequence([SEED,91,r]).spawn(2))
                sets=tuple(tuple(sorted(map(int,rng.choice(10,5,replace=False)))) for k in range(10))
                env=replace(BASE,floor=bool(int(z['L'])),ceil=bool(int(z['U'])))
                pol=Policy(rule=('A','D','random')[int(z['C'])],scope=('batch','remaining')[int(z['S'])],batch=1)
                w=replace(generate(BASE,SEED,r,phase=1),sets=sets)
                got=run(env,w,pol,trace=True)
                assert np.allclose(got['estimate'],y,atol=1e-12,rtol=0)
                W=np.array(got['W']);n=W+W.T;v=W.sum(1)
                perm=np.arange(len(y));perm[i],perm[j]=j,i
                check=np.array_equal(v[perm],v) and np.array_equal(n[np.ix_(perm,perm)],n)
                print(r,z['order'],i,j,check,flush=True)
                if not check:print(W)
                data.append(dict(block=r,order=z['order'],i=i+1,j=j+1,score_gap=y[j]-y[i],symmetric=check))
    assert all(d['symmetric'] for d in data)
    with (DATA.parent/'results'/'ties.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader();writer.writerows(data)
if __name__=='__main__': verify()
