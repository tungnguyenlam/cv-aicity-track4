"""Dev first stage with and without Ops-ColQwen: weights chosen on half A, reported on half B (needs runs/m7/{pool200,ops}_dev.json)."""
import sys; sys.path.insert(0,'.')
import numpy as np
from pathlib import Path
from scripts.m7 import Data
from src.rerank.fusion import split_halves
d=Data(Path('runs/m7'),'dev',['ops'],{})
n=len(d.recs); q=np.arange(n)
src=np.array([r['query_id'].startswith('ucc') for r in d.recs])
A,B=split_halves(n)
def rank(f):
    s=d.first(f); g=s[q,np.where(d.gt<0,0,d.gt)]; r=1+(s>g[:,None]).sum(1); return np.where(d.gt<0,10**6,r)
W=[(m,k,o) for o in np.arange(0,1.01,.1).round(1) for m in np.arange(0,1.01,.1).round(1) for k in [round(1-o-m,1)] if k>=0]
R={w:rank({'m2':w[0],'qwen':w[1],'ops':w[2]}) for w in W}
R['base']=rank({'base':1.})
f=lambda r,i:' '.join(f'{100*x:6.2f}' for x in ((1/r[i]).mean(),*( (r[i]<=k).mean() for k in (1,10,20,50))))
for nm,sel in (('all',np.ones(n,bool)),('ucc',src),('coco',~src)):
    a=[i for i in A if sel[i]]; b=np.array([i for i in B if sel[i]])
    best=max(W,key=lambda w:(1/R[w][a]).mean()); no=max([w for w in W if w[2]==0],key=lambda w:(1/R[w][a]).mean())
    x=1/R[best][b]-1/R['base'][b]; bs=np.random.default_rng(0).choice(x,(5000,len(x))).mean(1)*100
    print(f'{nm} n_B={len(b)}  mAP R@1 R@10 R@20 R@50\n  current   ',f(R['base'],b),'\n  no ops',no,f(R[no],b),'\n  best',best,f(R[best],b),f'  delta {100*x.mean():+.2f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}]')
