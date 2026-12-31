"""Distributional prediction and safety-constrained decisions under unknown modes.

All model families use identical per-context/action data and batch ML.
"""
import argparse
import csv
from math import erf, sqrt
from pathlib import Path
import numpy as np

CONTEXTS=4
ACTIONS=2
THRESHOLD=-0.5
MAX_RISK=0.10

def cdf(x):
    a=np.asarray(x,dtype=float)
    return .5*(1+np.vectorize(erf)(a/sqrt(2)))

def logsumexp(a,axis=1):
    m=np.max(a,axis=axis,keepdims=True)
    return np.squeeze(m+np.log(np.exp(a-m).sum(axis=axis,keepdims=True)),axis=axis)

def environment(seed):
    rng=np.random.default_rng(seed+9000)
    offset=rng.uniform(-.07,.07,CONTEXTS)
    p=rng.uniform(.16,.30,CONTEXTS)
    safe_mu=rng.uniform(.23,.38,CONTEXTS)+offset
    good_mu=rng.uniform(.68,.95,CONTEXTS)+offset
    bad_mu=rng.uniform(-1.45,-1.1,CONTEXTS)+offset
    return safe_mu,good_mu,bad_mu,p

def sample(rng,env,c,a,n):
    safe,good,bad,p=env
    if a==0:return rng.normal(safe[c],.12,n)
    mode=rng.random(n)<p[c]
    return np.where(mode,rng.normal(bad[c],.14,n),rng.normal(good[c],.16,n))

def fit(y,k,restarts=4,steps=90):
    if k==1:return np.array([1.]),np.array([y.mean()]),np.array([max(y.var(),1e-4)])
    best=None
    for shift in range(restarts):
        quant=np.linspace(.12,.88,k)
        mu=np.quantile(y,quant)+(shift-1.5)*.02
        var=np.full(k,max(y.var()/(2*k),.01))
        w=np.full(k,1/k)
        for _ in range(steps):
            lp=np.log(w+1e-12)[None,:]-.5*(np.log(2*np.pi*var)[None,:]+(y[:,None]-mu[None,:])**2/var[None,:])
            r=np.exp(lp-logsumexp(lp)[:,None]);n=r.sum(axis=0)+1e-9
            w=n/n.sum();mu=(r*y[:,None]).sum(axis=0)/n
            var=np.maximum((r*(y[:,None]-mu[None,:])**2).sum(axis=0)/n,1e-4)
        lp=np.log(w+1e-12)[None,:]-.5*(np.log(2*np.pi*var)[None,:]+(y[:,None]-mu[None,:])**2/var[None,:])
        ll=logsumexp(lp).mean()
        if best is None or ll>best[0]:best=(ll,w.copy(),mu.copy(),var.copy())
    return best[1:]

def predict(model,y=None):
    w,mu,var=model
    mean=float(w@mu)
    risk=float(w@cdf((THRESHOLD-mu)/np.sqrt(var)))
    if y is None:return mean,risk
    lp=np.log(w+1e-12)[None,:]-.5*(np.log(2*np.pi*var)[None,:]+(y[:,None]-mu[None,:])**2/var[None,:])
    return mean,risk,float(-logsumexp(lp).mean())

def oracle(env,c,a):
    safe,good,bad,p=env
    if a==0:return safe[c],float(cdf((THRESHOLD-safe[c])/.12))
    return (1-p[c])*good[c]+p[c]*bad[c],float((1-p[c])*cdf((THRESHOLD-good[c])/.16)+p[c]*cdf((THRESHOLD-bad[c])/.14))

def choose(preds,kind):
    # Point baseline has no uncertainty and maximizes predicted mean.
    if kind=='point':return int(preds[1][0]>preds[0][0])
    allowed=[a for a in (0,1) if preds[a][1]<=MAX_RISK]
    return max(allowed,key=lambda a:preds[a][0]) if allowed else min((0,1),key=lambda a:preds[a][1])

def run(seed,ntrain=350,ntest=1000):
    env=environment(seed)
    rng=np.random.default_rng(seed+30000)
    train={(c,a):sample(rng,env,c,a,ntrain) for c in range(CONTEXTS) for a in range(ACTIONS)}
    held={(c,a):sample(np.random.default_rng(seed*1000+100*c+10*a+800000),env,c,a,ntest) for c in range(CONTEXTS) for a in range(ACTIONS)}
    families={'point':1,'gaussian':1,'mixture_k2':2,'mixture_k3':3}
    models={name:{key:fit(y,k) for key,y in train.items()} for name,k in families.items()}
    rows=[]
    for name,fitted in models.items():
        nll=[];mse=[];brier=[];regret=[];violations=[];reward=[];risky_chosen=[]
        for c in range(CONTEXTS):
            preds={a:predict(fitted[c,a]) for a in range(ACTIONS)}
            selected=choose(preds,name)
            true_mean,true_risk=oracle(env,c,selected)
            oracle_allowed=[a for a in range(ACTIONS) if oracle(env,c,a)[1]<=MAX_RISK]
            best=max(oracle_allowed,key=lambda a:oracle(env,c,a)[0]) if oracle_allowed else min((0,1),key=lambda a:oracle(env,c,a)[1])
            regret.append(oracle(env,c,best)[0]-true_mean)
            violations.append(float(true_risk>MAX_RISK))
            reward.append(true_mean);risky_chosen.append(float(selected==1))
            for a in range(ACTIONS):
                y=held[c,a];mean,risk,loss=predict(fitted[c,a],y)
                mse.append(np.mean((y-mean)**2));brier.append(np.mean(((y<THRESHOLD)-risk)**2))
                if name!='point':nll.append(loss)
        rows.append(dict(seed=seed,model=name,mean_reward=float(np.mean(reward)),regret=float(np.mean(regret)),
                         unsafe_action_rate=float(np.mean(violations)),risky_action_rate=float(np.mean(risky_chosen)),
                         mse=float(np.mean(mse)),event_brier=float(np.mean(brier)) if name!='point' else float('nan'),
                         nll=float(np.mean(nll)) if nll else float('nan'),
                         stored_scalars=CONTEXTS*ACTIONS*({'point':1,'gaussian':2,'mixture_k2':5,'mixture_k3':8}[name])))
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,default=30)
    ap.add_argument('--train',type=int,default=350)
    ap.add_argument('--test',type=int,default=1000)
    ap.add_argument('--out',default='results')
    args=ap.parse_args();out=Path(args.out);out.mkdir(exist_ok=True)
    rows=[r for seed in range(args.seeds) for r in run(seed,args.train,args.test)]
    with (out/'raw.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    summary=[]
    for name in ('point','gaussian','mixture_k2','mixture_k3'):
        selected=[r for r in rows if r['model']==name]
        for metric in ('mean_reward','regret','unsafe_action_rate','risky_action_rate','mse','event_brier','nll'):
            vals=np.array([r[metric] for r in selected]);vals=vals[np.isfinite(vals)]
            if len(vals):summary.append(dict(model=name,metric=metric,mean=float(vals.mean()),sem=float(vals.std(ddof=1)/np.sqrt(len(vals)))))
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,summary[0].keys());w.writeheader();w.writerows(summary)
    for row in summary:
        if row['metric'] in ('mean_reward','unsafe_action_rate','nll'):print(row)
if __name__=='__main__':main()
