"""Seconds per survey for each Stage 2 rule."""
from btsim import *
P=[Policy(rule=r,scope=s) for r,s in (("A","all"),("A","batch"),("D","all"),("D","batch"),("v","batch"),("w","batch"),("conn","batch"),("exp","batch"),("random","batch"))]+[Policy(batch=5),Policy(batch=0),Policy(rule='conn',scope='batch',batch=0)]
print(' '*18,[p.stage2 for p in P])
for env in [Env(),Env(M=10),Env(n=30,M=20),Env(n=100,K=300,M=10),Env(n=100,K=300,M=30,share=.6)]:
    o=simulate(env,P,1,0); print(env.n,env.K,env.M,env.share,'unres',o[:,15].max(),'status',set(map(int,o[:,0])),'sec',o[:,13].round(2),'mse',o[:,1].round(3))
