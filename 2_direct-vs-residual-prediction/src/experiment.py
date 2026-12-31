"""Reproducible online direct versus residual prediction experiment."""
import argparse
import csv
from pathlib import Path
import numpy as np

D=8; A=4; P=D+A+1
RATIOS=(.2,.5,.8,.95)

def features(x,a):
    z=np.zeros(P); z[:D]=x;z[D+a]=1.;z[-1]=1.;return z

def world(seed=2026):
    rng=np.random.default_rng(seed)
    mats=rng.normal(0,.16,(A,D,D)); offsets=rng.normal(0,.18,(A,D));
    mats[0]*=0;offsets[0]*=0
    return mats,offsets

def sample(rng,mats,offsets,action=None,idle=.5):
    x=rng.uniform(-1,1,D)
    a=(0 if rng.random()<idle else int(rng.integers(1,A))) if action is None else action
    delta=(.32*np.tanh(mats[a]@x+offsets[a]))
    # Small sensor noise for every action, including idle.
    delta+=rng.normal(0,.002,D)
    return x,a,x+delta,delta

def eval_models(weights,mats,offsets,seed=314159,n=2400,threshold=.05):
    rng=np.random.default_rng(seed)
    accum={k:np.zeros(6) for k in weights}
    for i in range(n):
        x,a,y,d=sample(rng,mats,offsets,action=i%A)
        z=features(x,a);mask=np.abs(d)>=threshold
        for name,w in weights.items():
            pred=x if name=='persistence' else (w@z+(x if name=='residual' else 0))
            err=(pred-y)**2
            acc=accum[name];acc[0]+=err.sum();acc[1]+=D;acc[2]+=err[~mask].sum();acc[3]+=(~mask).sum();acc[4]+=err[mask].sum();acc[5]+=mask.sum()
    return {k:(v[0]/v[1],v[2]/max(v[3],1),v[4]/max(v[5],1)) for k,v in accum.items()}

def run(seed,ratio,steps=1600,lr=.055,checkpoints=(0,25,50,100,200,400,800,1600)):
    mats,offsets=world();rng=np.random.default_rng(seed)
    w={'direct':np.zeros((D,P)),'residual':np.zeros((D,P)),'persistence':None}
    rows=[]
    for t in range(steps+1):
        if t in checkpoints:
            scores=eval_models(w,mats,offsets,seed=90000+seed,n=1200)
            for name,(all_,small,large) in scores.items():
                rows.append(dict(seed=seed,idle_fraction=ratio,step=t,model=name,mse_all=all_,mse_small=small,mse_large=large))
        if t==steps:break
        x,a,y,d=sample(rng,mats,offsets,idle=ratio);z=features(x,a)
        for name,target in [('direct',y),('residual',d)]:
            pred=w[name]@z
            w[name]+=lr*np.outer(target-pred,z)/(1+np.dot(z,z))
    return rows

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seeds',type=int,default=20);parser.add_argument('--steps',type=int,default=1600);parser.add_argument('--output',default='results');args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    checkpoints=tuple(sorted(set([0,25,50,100,200,400,800,args.steps])))
    rows=[r for ratio in RATIOS for seed in range(args.seeds) for r in run(seed,ratio,args.steps,checkpoints=checkpoints)]
    with (out/'learning_curves.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=[]
    for ratio in RATIOS:
        for model in ('persistence','direct','residual'):
            selected=[r for r in rows if r['idle_fraction']==ratio and r['model']==model and r['step']==args.steps]
            summary.append(dict(idle_fraction=ratio,model=model,**{k:float(np.mean([r[k] for r in selected])) for k in ('mse_all','mse_small','mse_large')}))
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    print('ratio model mse_all mse_small mse_large')
    for r in summary:print(f"{r['idle_fraction']:.2f} {r['model']:11s} {r['mse_all']:.6f} {r['mse_small']:.6f} {r['mse_large']:.6f}")

if __name__=='__main__':main()
