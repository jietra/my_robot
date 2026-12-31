"""Matched-stream capacity sweep: learned prototype mixture vs conditional MDN SGD.
Minimal reproducible synthetic control; not a universal capacity comparison.
"""
import csv
from pathlib import Path
import numpy as np
CONFIGS=(('proto',3,2),('proto',6,2),('proto',3,4),('mdn',2,0),('mdn',4,0),('mdn',8,0))

def softmax(z):
    z=z-np.max(z);a=np.exp(z);return a/a.sum()

def run(seed,overlap,family,P,K,rate=.015,steps=70):
    rng=np.random.default_rng(seed);d=3
    true=(1-overlap)*np.eye(3)+overlap*np.ones((3,3))/3
    batches=[]
    for j in (0,1,2,0):
        x=true[j]+rng.normal(0,.17,(steps,d))
        y=.35*j+rng.choice([-1.,1.],steps)*(.85+.25*j)+rng.normal(0,.20,steps)
        batches.append((x,y))
    pr=np.random.default_rng(seed+100000);probes=[]
    for j in range(3):
        x=true[j]+pr.normal(0,.17,(90,d))
        y=.35*j+pr.choice([-1.,1.],90)*(.85+.25*j)+pr.normal(0,.20,90)
        probes.append((x,y))
    if family=='proto':
        centers=np.random.default_rng(seed+777).normal(0,.32,(P,d))
        mu=np.tile(np.linspace(-.8,.8,K),(P,1));var=np.full((P,K),.35);pi=np.full((P,K),1/K)
        state=P*d+3*P*K
    else:
        K=P;f=d+1
        logits=np.zeros((K,f));means=np.zeros((K,f));means[:,0]=np.linspace(-.8,.8,K)
        logs=np.full(K,np.log(.6));state=K*(2*f+1)
    def prob(x,y):
        if family=='proto':
            z=-np.sum((centers-x)**2,axis=1)/.16;q=softmax(z)
            term=pi/np.sqrt(2*np.pi*var)*np.exp(-.5*(y-mu)**2/var)
            return max(float(np.sum(q[:,None]*term)),1e-30)
        f=np.r_[1.,x];q=softmax(logits@f);m=means@f;v=np.exp(2*np.clip(logs,-2.5,1.5))
        return max(float(np.sum(q/np.sqrt(2*np.pi*v)*np.exp(-.5*(y-m)**2/v))),1e-30)
    def score(j):
        x,y=probes[j];return float(np.mean([-np.log(prob(xx,yy)) for xx,yy in zip(x,y)]))
    records=[]
    for phase,(xx,yy) in enumerate(batches):
        for x,y in zip(xx,yy):
            if family=='proto':
                q=softmax(-np.sum((centers-x)**2,axis=1)/.16)
                comp=pi/np.sqrt(2*np.pi*var)*np.exp(-.5*(y-mu)**2/var)
                r=q[:,None]*comp;r/=max(r.sum(),1e-30)
                old=mu.copy();centers+=.025*q[:,None]*(x-centers)
                gain=np.minimum(.25,rate*r);mu+=gain*(y-old)
                var=np.clip((1-gain)*var+gain*(y-old)**2,.025,3.)
                pi=.995*pi+.005*r/np.maximum(q[:,None],1e-12);pi/=pi.sum(axis=1,keepdims=True)
            else:
                f=np.r_[1.,x];q=softmax(logits@f);m=means@f;v=np.exp(2*np.clip(logs,-2.5,1.5))
                c=q/np.sqrt(2*np.pi*v)*np.exp(-.5*(y-m)**2/v);r=c/(c.sum()+1e-30)
                gl=(q-r)[:,None]*f;gm=(r*(m-y)/v)[:,None]*f;gs=r*(1-(y-m)**2/v)
                logits-=rate*np.clip(gl,-5,5);means-=rate*np.clip(gm,-5,5);logs=np.clip(logs-rate*np.clip(gs,-5,5),-2.5,1.5)
        nll=[score(j) for j in range(3)]
        records.append(dict(seed=seed,overlap=overlap,model=f'{family}_P{P}_K{K}',phase=phase,old_A=nll[0],overall=float(np.mean(nll)),state_scalars=state))
    return records

def main():
    out=Path(__file__).resolve().parents[1]/'results';rates=(.003,.015,.05)
    rows=[];chosen={}
    for o in (0.,.5,.9):
        for family,P,K in CONFIGS:
            key=f'{family}_P{P}_K{P if family=="mdn" else K}'
            scores=[np.mean([run(s,o,family,P,K,r)[2]['overall'] for s in range(100,104)]) for r in rates]
            rate=rates[int(np.argmin(scores))];chosen[(o,key)]=rate
            rows.extend(rr for s in range(200,216) for rr in run(s,o,family,P,K,rate))
    with (out/'pareto_raw.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (out/'pareto_summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['overlap','model','rate','state_scalars','acquisition_A','retention_A','forgetting_A','overall_C'])
        for (o,key),rate in chosen.items():
            a=[r for r in rows if r['overlap']==o and r['model']==key and r['phase']==0]
            c=[r for r in rows if r['overlap']==o and r['model']==key and r['phase']==2]
            w.writerow([o,key,rate,c[0]['state_scalars'],*[round(float(v),5) for v in (np.mean([r['old_A'] for r in a]),np.mean([r['old_A'] for r in c]),np.mean([v['old_A']-u['old_A'] for u,v in zip(a,c)]),np.mean([r['overall'] for r in c]))]])
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,o in zip(axs,(0.,.5,.9)):
        for family,P,K in CONFIGS:
            key=f'{family}_P{P}_K{P if family=="mdn" else K}'
            z=[r for r in csv.DictReader((out/'pareto_summary.csv').open()) if float(r['overlap'])==o and r['model']==key][0]
            color='#059669' if family=='proto' else '#dc2626';marker='s' if family=='proto' else '^'
            ax.scatter(float(z['state_scalars']),float(z['retention_A']),color=color,marker=marker,s=80)
            ax.annotate(key.replace('_',' '),(float(z['state_scalars'])+1,float(z['retention_A'])),fontsize=7)
        ax.set_title(f'Overlap {o}');ax.set_xlabel('Persistent state (scalars)');ax.grid(alpha=.2)
    axs[0].set_ylabel('Old A NLL after C (lower better)');fig.tight_layout();fig.savefig(out/'pareto.png',dpi=180);fig.savefig(out/'pareto.pdf');plt.close(fig)
if __name__=='__main__':main()
