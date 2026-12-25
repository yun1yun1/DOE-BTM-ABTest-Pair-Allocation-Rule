"""Integer, exhaustive sign reversal distributions of paired rank contrasts."""
from collections import Counter
from fractions import Fraction as Q
from math import comb,gcd
from functools import reduce
from pathlib import Path
from itertools import product
import csv,sys

ROOT=Path(__file__).resolve().parents[1]
def paired_exact(d):
    # All 2^R sign vectors. Equal absolute scores are collected in a
    # polynomial; integer arithmetic includes every sign pattern.
    units=reduce(gcd,(abs(a) for a in d),0) or 1
    a=[abs(x)//units for x in d if x]
    threshold=abs(sum(d))//units
    if not a or not threshold:return Q(1)
    bound=(sum(a)-threshold)//2
    # Only the lower tail is needed; the upper tail is its mirror image.
    # Pack coefficients in base 2^(n+1) to avoid carries.
    width=len(a)+1
    mask=(1<<((bound+1)*width))-1
    poly=1
    for u in sorted(a):poly=(poly+(poly<<(u*width)))&mask
    tail=poly%((1<<width)-1)
    return Q(2*tail,2**len(a))
def compare(data,name,vec,den):
    d=list(vec)
    p=paired_exact(d);avg=Q(sum(d),den*len(d))
    data.append(dict(term=name,n=len(d),neg=sum(v<0 for v in d),equal=d.count(0),pos=sum(v>0 for v in d),
                     mean_fraction=str(avg),mean=float(avg),p_fraction=str(p),p=float(p),holm='',holm_fraction=''))
    return p
def main(kind):
    matrix={};n=10 if kind=='small' else 50
    with (ROOT/'data'/(kind+'.csv')).open() as file:
        for z in csv.DictReader(file):
            if z['status']!='ok':continue
            if kind in ('original','equal','budget'):key=(int(z['C']),int(z['people']))
            elif kind=='verify':key=(int(z['b']),int(z['h']))
            elif kind=='switch':key=(float(z['gamma']),int(z['h']))
            else:
                key=tuple(int(z[k]) for k in 'SLUC')
                if kind=='factor':key+=((int(z['b'])-1)//4,)
            u=Q(z['mae'])*2*n
            assert u.denominator==1
            matrix.setdefault(int(z['block']),{})[key]=int(u)
    data=[]
    if kind in ('small','factor'):
        k=4+int(kind=='factor')
        levels=list(product(range(2),repeat=k))
        base=[row for row in matrix.values() if all(a in row for a in levels)]
        for term in (['SL','SU','S','C','LC','SC','LU']+(['B','SB'] if k==5 else [])):
            signs=[reduce(lambda v,i:v*(2*a['SLUCB'.index(i)]-1),term,1) for a in levels]
            weights=[sum(z[a]*s for a,s in zip(levels,signs)) for z in base]
            compare(data,term,weights,2*n*2**(k-len(term)))
        first,second=sorted(data[:2],key=lambda row:Q(row['p_fraction']))
        p=min(Q(1),Q(first['p_fraction'])*2)
        for row,val in ((first,p),(second,max(p,Q(second['p_fraction'])))):
            row['holm']=float(val);row['holm_fraction']=str(val)
    elif kind in ('original','equal','budget'):
        for a,b in [(0,2),(1,2),(0,1)]:
            compare(data,str(a)+'-'+str(b),[v[a,100]-v[b,100] for v in matrix.values() if (a,100) in v and (b,100) in v],2*n)
        if kind=='original':
            prior=Q(0)
            for i,d in enumerate(sorted(data,key=lambda x:Q(x['p_fraction']))):
                prior=max(prior,min(Q(1),(len(data)-i)*Q(d['p_fraction'])))
                d['holm']=float(prior)
                d['holm_fraction']=str(prior)
        if kind!='original':
            for c in (0,1,2):
                compare(data,str(c)+'_300-100',[v[c,300]-v[c,100] for v in matrix.values() if (c,300) in v and (c,100) in v],2*n)
    elif kind=='switch':
        for g in (0,.5,1):
            v=[tuple(row[g,h] for h in (0,5,10,15)) for row in matrix.values() if all((g,h) in row for h in (0,5,10,15))]
            compare(data,str(g)+'_delayed',[a+b+c-3*x for x,a,b,c in v],2*n*3)
            compare(data,str(g)+'_L',[c-a for x,a,b,c in v],2*n)
            compare(data,str(g)+'_Q',[a-2*b+c for x,a,b,c in v],2*n)
    elif kind=='verify':
        import json
        key=tuple(json.loads((ROOT/'results'/'chosen.json').read_text()))
        for ref in sorted(set(a for v in matrix.values() for a in v)-{key}):
            compare(data,'chosen-vs-'+str(ref),[v[key]-v[ref] for v in matrix.values() if key in v and ref in v],2*n)
    with (ROOT/'results'/(kind+'_exact.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    for d in data:print(kind,d['term'],d['n'],d['mean_fraction'],d['mean'],d['p'],d['holm'])
if __name__=='__main__':
    for case in [[-2,3,5,-3],[0,2,1,5],[-5,5,0],[3,3,3,3,3]]:
        assert paired_exact(case)==Q(sum(abs(sum(x*s for x,s in zip(case,sg)))>=abs(sum(case)) for sg in product((-1,1),repeat=len(case))),2**len(case))
    for kind in sys.argv[1:] or ['small','factor','original','budget','equal','switch','verify']:main(kind)
