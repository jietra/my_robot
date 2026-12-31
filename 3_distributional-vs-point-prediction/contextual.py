"""Controlled conditional representation ablation: matched lookup contexts, batch ML.

This isolates output families, not optimizer or forgetting. Variances are learned.
"""
import argparse
import csv
from pathlib import Path
import numpy as np

CONTEXTS = 3
NOISE = (0.12, 0.20, 0.28)
SEPARATIONS = (0.0, 0.25, 0.55, 0.9)


def data(rng, sep, n):
    context = rng.integers(CONTEXTS, size=n)
    sign = rng.choice([-1., 1.], size=n)
    center = np.array([-.45, .05, .55])[context]
    y = center + sign * sep + rng.normal(size=n)*np.asarray(NOISE)[context]
    return context, y


def logsumexp(a, axis=-1):
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.exp(a-m).sum(axis=axis, keepdims=True)),axis=axis)


def fit_gaussian(y):
    return float(y.mean()), float(max(y.var(),1e-4))


def fit_mixture(y, iterations=120, restarts=4):
    """Fit a 2-component 1D Gaussian mixture with free means, variances, weights.

    Deterministic quantile-based initializations; select maximum training likelihood.
    """
    best = None
    for scale in (0.6, 0.9, 1.1, 1.4)[:restarts]:
        mu = np.quantile(y,[.25,.75])*scale + (1-scale)*y.mean()
        var = np.full(2,max(y.var()*.35, .005))
        weight = np.array([.5,.5])
        for _ in range(iterations):
            lp = np.log(weight+1e-12)[None,:] -.5*(np.log(2*np.pi*var)[None,:]+(y[:,None]-mu[None,:])**2/var[None,:])
            resp = np.exp(lp-logsumexp(lp)[:,None]); count=resp.sum(axis=0)+1e-8
            weight = count/count.sum()
            mu = (resp*y[:,None]).sum(axis=0)/count
            var = np.maximum((resp*(y[:,None]-mu[None,:])**2).sum(axis=0)/count,1e-4)
        lp = np.log(weight+1e-12)[None,:]-.5*(np.log(2*np.pi*var)[None,:]+(y[:,None]-mu[None,:])**2/var[None,:])
        ll = logsumexp(lp).mean()
        if best is None or ll>best[0]: best=(ll,weight.copy(),mu.copy(),var.copy())
    return best[1:]


def eval_model(context, y, fitted, kind):
    mse=[]; nll=[]
    for c in range(CONTEXTS):
        v=y[context==c]
        if kind=='point':
            mean=fitted[c]; mse.extend((v-mean)**2)
        elif kind=='gaussian':
            mean,var=fitted[c]
            mse.extend((v-mean)**2)
            nll.extend(.5*(np.log(2*np.pi*var)+(v-mean)**2/var))
        else:
            w,mu,var=fitted[c]
            mean=w@mu
            mse.extend((v-mean)**2)
            lp=np.log(w+1e-12)[None,:]-.5*(np.log(2*np.pi*var)[None,:]+(v[:,None]-mu[None,:])**2/var[None,:])
            nll.extend(-logsumexp(lp))
    return float(np.mean(mse)),float(np.mean(nll)) if nll else float('nan')


def run(seed, separation, train=900, test=1200):
    tr_c,tr_y=data(np.random.default_rng(50000+seed),separation,train)
    te_c,te_y=data(np.random.default_rng(80000+seed),separation,test)
    models={'point':{},'gaussian':{},'mixture':{}}
    for c in range(CONTEXTS):
        values=tr_y[tr_c==c]
        models['point'][c]=float(values.mean())
        models['gaussian'][c]=fit_gaussian(values)
        models['mixture'][c]=fit_mixture(values)
    out=[]
    for name,fitted in models.items():
        mse,nll=eval_model(te_c,te_y,fitted,name)
        out.append(dict(seed=seed,separation=separation,model=name,mse=mse,nll=nll,
                        parameters={'point':3,'gaussian':6,'mixture':15}[name]))
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,default=20)
    ap.add_argument('--train',type=int,default=900)
    ap.add_argument('--test',type=int,default=1200)
    ap.add_argument('--out',default='results')
    args=ap.parse_args(); out=Path(args.out);out.mkdir(exist_ok=True)
    rows=[r for sep in SEPARATIONS for seed in range(args.seeds) for r in run(seed,sep,args.train,args.test)]
    with (out/'contextual_raw.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    summary=[]
    for sep in SEPARATIONS:
        for model in ('point','gaussian','mixture'):
            selected=[r for r in rows if r['separation']==sep and r['model']==model]
            for metric in ('mse','nll'):
                vals=np.array([r[metric] for r in selected]);vals=vals[np.isfinite(vals)]
                if len(vals):summary.append(dict(separation=sep,model=model,metric=metric,mean=float(vals.mean()),sem=float(vals.std(ddof=1)/np.sqrt(len(vals)))))
    with (out/'contextual_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,summary[0].keys());w.writeheader();w.writerows(summary)
    for row in summary:
        if row['metric']=='nll':print(row)
if __name__=='__main__':main()
