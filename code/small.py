"""Exact enumeration of legal actions, with common random numbers in each block."""
import argparse
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import itertools, csv, json
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from btplan.simulation import Environment, generate, run, Policy
from btplan.followup import ranks
from btplan.constraints import Tester

BASE=Environment(n=10,testers=10,M=6)
DATA=Path(__file__).resolve().parents[1]/'data'
DESIGN=list(itertools.product((0,1),repeat=4))
SEED=241201
def one(block):
    rng,order=map(np.random.default_rng,np.random.SeedSequence([SEED,91,block]).spawn(2))
    sets=tuple(tuple(sorted(map(int,rng.choice(10,5,replace=False)))) for i in range(10))
    world=replace(generate(BASE, SEED, block, phase=1),sets=sets)
    arms=DESIGN+[(0,1,1,2)]
    order.shuffle(arms)
    rows=[]
    for index,(s,l,u,c) in enumerate(arms):
        cfg=replace(BASE,floor=bool(l),ceil=bool(u))
        pol=Policy(rule=('A','D','random')[c],scope=('batch','remaining')[s],batch=1)
        got=run(cfg,world,pol)
        assert not got['exchanges']
        rec=dict(block=block,order=index+1,S=s,L=l,U=u,C=c,status=got['status'],
                 comparisons=got['t'],switch=got['switched_at'],stage2=got['stage2_pairs'],
                 mse=got['mse'],mae=None,rmse=None,overlap=None,top_mae=None)
        if got['status']=='ok':
            assert got['t']==60
            rec.update(ranks(world.beta,np.round(got['estimate'],9),3))
        rec.update(beta=json.dumps(world.beta.tolist()),estimate=json.dumps(got['estimate']))
        rows.append(rec)
    return rows

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=DATA/'small.csv')
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--blocks',type=int,default=512)
    opt=ap.parse_args()
    sizes=[len(list(Tester.make(range(5),6,l,u).actions((),6))) for l,u in itertools.product((0,1),repeat=2)]
    assert sizes==[210,135,85,70]
    with opt.out.open('x',newline='') as f, Pool(opt.workers) as pool:
        for i,rows in enumerate(pool.imap(one,range(opt.blocks))):
            if not i:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            if (i+1)%32==0: print('Completed',i+1,'blocks',flush=True)
