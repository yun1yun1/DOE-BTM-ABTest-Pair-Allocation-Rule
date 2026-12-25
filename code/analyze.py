"""Paired factorial effects, ANOVA components, aliases, orthogonal contrasts and RSM."""
from pathlib import Path
from itertools import product,combinations
import json,sys
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from fractions import Fraction as Q
import sympy as sp
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
metrics=['mae','mse','overlap']
def stats(x):
    z=np.array(x,float);z=z[np.isfinite(z)]
    n=len(z);m=z.mean();se=z.std(ddof=1)/np.sqrt(n)
    u=m/se if se>0 else np.nan
    return dict(n=n,estimate=m,mcse=se,t=u)
def read(kind):
    df=pd.read_csv(DATA/(kind+'.csv'))
    assert df.groupby('block').beta.nunique().max()==1
    assert (df.status.eq('ok')==df.mae.notna()).all()
    assert df.groupby('block').order.nunique().equals(df.groupby('block').size())
    print(kind,len(df),df.status.value_counts().to_dict())
    return df
def store(table,name):
    table.to_csv(OUT/(name+'.csv'),index=False,float_format='%.11g')
def cells(df,keys,kind):
    measures=metrics+['rmse','top_mae','comparisons','stage2']
    if 'updates' in df:
        measures+=[k for k in ['updates','fits','mean_size','all_pairs','integral','unseen'] if k in df]+['switched','active']
        df=df.assign(switched=(df.switch>=0).astype(float),active=(df.stage2>0).astype(float))
    g=df.groupby(keys)
    out=g[measures].mean().assign(n=g.size(),success=g.mae.count()).reset_index()
    store(out,kind+'_means')
    return out
def matrix(df,keys,metric):
    return df.pivot(index='block',columns=keys,values=metric).sort_index(axis=1)
def factorial(kind):
    df=read(kind);large=kind=='factor'
    if large:df['B']=(df.b==5).astype(int)
    factors=list('SLUC')+(['B'] if large else [])
    means=cells(df,factors,kind)
    main=df[df.C<2]
    allstats=[]; hh=[]; partition=[]; extra=[];stack=[]
    for met in metrics:
        mat=matrix(main,factors,met).dropna()
        X=np.asarray(mat.columns.to_list())*2-1
        R,J=mat.shape
        assert J==2**len(factors)
        y=mat.to_numpy()
        ss_block=J*np.sum((y.mean(1)-y.mean())**2);ss_total=((y-y.mean())**2).sum()
        ss_treat=R*((y.mean(0)-y.mean())**2).sum()
        partition.append(dict(metric=met,R=R,total=ss_total,blocks=ss_block,treatment=ss_treat,
                              error=ss_total-ss_block-ss_treat))
        check_ss=0.;check_err=0.
        for k in range(1,len(factors)+1):
            for idx in combinations(range(len(factors)),k):
                term=''.join(factors[j] for j in idx)
                signs=X[:,idx].prod(1)
                beta=y@signs/J
                est=2**k*beta
                stat=stats(est)
                ss=R*J*beta.mean()**2; sse=J*((beta-beta.mean())**2).sum()
                check_ss+=ss;check_err+=sse
                allstats.append(dict(metric=met,term=term,**stat,SS=ss,SS_block_term=sse,F=stat['t']**2))
                if k<3:
                    stack.extend(dict(block=r,metric=met,term=term,value=x) for r,x in zip(mat.index,est))
                if not large and term in ('SU','SL','LC','UC'):
                    for sign in [1,-1]:
                        keep=X.prod(1)==sign
                        v=y[:,keep]@signs[keep]/sum(keep)*4
                        hh.append(dict(metric=met,term=term,sign=sign,**stats(v)))
        assert np.isclose(check_ss,ss_treat) and np.isclose(check_err,ss_total-ss_treat-ss_block)
        for key in ['L','U','C']+(['B'] if large else []):
            for level in (0,1):
                keep=X[:,factors.index(key)]==2*level-1
                v0=y[:,keep&(X[:,0]==-1)].mean(1);v1=y[:,keep&(X[:,0]==1)].mean(1)
                extra.append(dict(metric=met,term=key+str(level),current=v0.mean(),plan=v1.mean(),**stats(v1-v0)))
    agg=pd.DataFrame(allstats)
    store(agg,kind+'_effects');store(pd.DataFrame(partition),kind+'_anova')
    store(pd.DataFrame(stack),kind+'_block_effects');store(pd.DataFrame(extra),kind+'_scope')
    if hh:
        hh=pd.DataFrame(hh);store(hh,'halves')
        for met in metrics:
            for a,b in [('SU','LC'),('SL','UC')]:
                eff=agg[agg.metric==met].set_index('term').estimate
                for sign in [-1,1]:
                    x=hh[(hh.metric==met)&(hh.term==a)&(hh.sign==sign)].estimate.iloc[0]
                    assert abs(x-eff[a]-sign*eff[b])<1e-10
    print(agg[(agg.metric=='mae')&agg.term.isin(['S','C','SL','SU','SB','LC','B'])][['term','n','estimate','mcse','F']].round(6).to_string(index=False))
    reference=df[(df.L==1)&(df.U==1)&(df.S==0)].copy()
    if large:reference=reference[reference.b==1]
    reference_results(reference,kind)
def original():
    df=read('original')
    assert (df.groupby('block').comparisons.nunique()==1).all()
    print(cells(df,['C'],'original').to_string(index=False))
    reference_results(df,'original')
def reference_results(reference,kind):
    refout=[]
    for met in metrics:
        vals=matrix(reference,['C'],met)
        for c in [0,1,2]:
            v=vals[c]
            refout.append(dict(metric=met,rule=c,**stats(v)))
        for a,b in [(0,2),(1,2),(0,1)]:
            refout.append(dict(metric=met,rule=f'{a}-{b}',**stats(vals[a]-vals[b])))
    refout=pd.DataFrame(refout);store(refout,kind+'_ref')
    print(refout[['metric','rule','n','estimate','mcse']].round(6).to_string(index=False))
    positions=[]
    for rule,group in reference[reference.status=='ok'].groupby('C'):
        true=np.array(group.beta.map(json.loads).tolist())
        fitted=np.array(group.estimate.map(json.loads).tolist())
        if kind=='small':fitted=np.round(fitted,9)
        real=np.argsort(-true,axis=1)
        ranked=np.take_along_axis(rankdata(-fitted,method='average',axis=1),real,axis=1)
        for i,v in enumerate(ranked.T):
            positions.append(dict(rule=rule,rank=i+1,mae=np.abs(v-i-1).mean(),
                                  mean_rank=v.mean(),q10=np.quantile(v,.1),q90=np.quantile(v,.9)))
    store(pd.DataFrame(positions),kind+'_positions')
def equal():budget('equal')
def budget(kind='budget'):
    df=read(kind)
    assert (df.comparisons==(3000 if kind=='equal' else 600)).all()
    means=cells(df,['people','M','C'],kind)
    print(means[['people','C','mae','overlap','mse']].round(6))
    out=[]
    for met in metrics:
        vals=matrix(df,['people','C'],met)
        for c in (0,1,2):
            for a,b in [(150,100),(300,100),(300,150)]:
                out.append(dict(metric=met,rule=c,contrast=f'{a}-{b}',**stats(vals[a,c]-vals[b,c])))
        for c in (0,1):
            out.append(dict(metric=met,rule=c,contrast='300-100 vs random',
                             **stats((vals[300,c]-vals[100,c])-(vals[300,2]-vals[100,2]))))
    store(pd.DataFrame(out),kind+'_contrasts')
def switch():
    df=read('switch')
    means=cells(df,['gamma','h'],'switch')
    print(means[['gamma','h','mae','mse','comparisons','switched','active','stage2','success']].round(5))
    weights=np.array([[-1,1/3,1/3,1/3],[0,-1,0,1],[0,1,-2,1]])
    assert np.allclose(weights@weights.T,np.diag((weights**2).sum(1)))
    out=[]
    for met in metrics:
        by={}
        for gamma,group in df.groupby('gamma'):
            mat=matrix(group,['h'],met).dropna()
            for label,w in zip(('delayed-now','linear','quadratic'),weights):
                v=mat@w;by[gamma,label]=v
                out.append(dict(metric=met,gamma=gamma,term=label,**stats(v)))
            for h in [5,10,15]:
                out.append(dict(metric=met,gamma=gamma,term=f'{h}-0',**stats(mat[h]-mat[0])))
        for term in ('delayed-now','linear','quadratic'):
            out.append(dict(metric=met,gamma='1 vs 0',term=term,**stats(by[1,term]-by[0,term])))
    store(pd.DataFrame(out),'switch_contrasts')
def designmat(points):
    x,z=(np.asarray(points,dtype=float).T-np.array([[3],[10]]))/np.array([[2],[5]])
    return np.column_stack((np.ones(len(x)),x,z,x*z,x*x,z*z))
def surface():
    df=read('surface')
    cells(df,['b','h'],'surface')
    y=matrix(df,['b','h'],'mae').dropna()
    X=designmat(y.columns.to_list())
    def row(b,h):
        x,z=sp.Rational(b-3,2),sp.Rational(h-10,5)
        return [1,x,z,x*z,x*x,z*z]
    design=sp.Matrix([row(*p) for p in y.columns])
    Y=sp.Matrix([[sp.Rational(str(v)) for v in y[col]] for col in y.columns])
    assert all((v*100).is_integer for v in Y)
    fits=(design.T*design).inv()*design.T*Y
    assert (design.T*(Y-design*fits)).is_zero_matrix
    coef=fits*sp.ones(len(y),1)/len(y)
    labels=['intercept','x','z','xz','xx','zz']
    store(pd.DataFrame([dict(term=k,exact=str(c),**stats(v)) for k,c,v in zip(labels,coef,np.array(fits,float))]),'surface_coef')
    points=list(product(range(1,6),range(5,16)))
    pred=sp.Matrix([row(*p) for p in points])*coef
    grid=pd.DataFrame(points,columns=['b','h']).assign(predicted=[float(z) for z in pred],fraction=[str(z) for z in pred])
    grid=grid.merge(y.mean().rename('observed').reset_index(),how='left',on=['b','h'])
    store(grid,'surface_grid')
    choice=min(zip(pred,points))[1]
    (OUT/'chosen.json').write_text(json.dumps(choice)+'\n')
    print('Fitted coefficients:',coef,'minimum:',choice,min(pred),'max absolute discrepancy',max(abs(X@np.array(coef,float).ravel()-y.mean().values)))
    print(grid.dropna().round(6))
    # Three contrasts span the lack of fit to a total degree-2 polynomial.
    a=np.array([-1,0,1]);q=np.array([1,-2,1])
    diag=[]
    for name,weight in [('LQ',np.kron(a,q)),('QL',np.kron(q,a)),('QQ',np.kron(q,q))]:
        assert np.allclose(weight@X,0)
        diag.append(dict(name=name,**stats(y@weight)))
    store(pd.DataFrame(diag),'surface_diagnostics')
    return choice
def verify():
    df=read('verify')
    grid=pd.read_csv(OUT/'surface_grid.csv')
    chosen=tuple(json.loads((OUT/'chosen.json').read_text()))
    assert chosen==min((Q(r.fraction),(r.b,r.h)) for r in grid.itertuples())[1]
    cell=cells(df,['b','h'],'verify')
    print('chosen',chosen,cell[['b','h','mae','overlap','mse','updates','active']])
    out=[]
    for met in metrics+['updates']:
        y=matrix(df,['b','h'],met)
        for b,h in y.columns:
            out.append(dict(metric=met,term='level',b=b,h=h,**stats(y[b,h])))
            if (b,h)!=chosen:
                out.append(dict(metric=met,term='chosen minus comparison',b=b,h=h,**stats(y[chosen]-y[b,h])))
    store(pd.DataFrame(out),'verify_contrasts')
if __name__=='__main__':
    for kind in sys.argv[1:] or ['small','original','factor','budget','equal','switch','surface','verify']:
        if kind in ('small','factor'):factorial(kind)
        else:globals()[kind]()
