"""Prototype count P versus Gaussian components K, with validation-selected update rates."""
from pathlib import Path
import csv
import numpy as np
PGRID=(2,3,6,12);KGRID=(1,2,4,8);OVERLAPS=(0.,.5,.9)

def world(seed,overlap,steps=90):
    rng=np.random.default_rng(seed)
    centers=(1-overlap)*np.eye(3)+overlap*np.ones((3,3))/3
    batches=[]
    for j in (0,1,2,0):
        xx=centers[j]+rng.normal(0,.17,(steps,3))
        yy=.35*j+rng.choice([-1.,1.],steps)*(.85+.25*j)+rng.normal(0,.20,steps)
        batches.append((xx,yy))
    pr=np.random.default_rng(seed+100000);probes=[]
    for j in range(3):
        xx=centers[j]+pr.normal(0,.17,(90,3))
        yy=.35*j+pr.choice([-1.,1.],90)*(.85+.25*j)+pr.normal(0,.20,90)
        probes.append((xx,yy))
    return batches,probes

def run(seed,overlap,P,K,rate=.04,steps=90):
    batches,probes=world(seed,overlap,steps);rng=np.random.default_rng(seed+777)
    centers=rng.normal(0,.32,(P,3));mu=np.tile(np.linspace(-.8,.8,K),(P,1));var=np.full((P,K),.35);pi=np.full((P,K),1/K)
    usage=np.zeros(P)
    def gate(x):
        z=-np.sum((centers-x)**2,axis=1)/.16;z-=z.max();q=np.exp(z);return q/q.sum()
    def score(j):
        xx,yy=probes[j];values=[]
        for x,y in zip(xx,yy):
            q=gate(x)
            comps=pi/np.sqrt(2*np.pi*var)*np.exp(-.5*(y-mu)**2/var)
            values.append(-np.log(max(float(np.sum(q[:,None]*comps)),1e-30)))
        return float(np.mean(values))
    records=[]
    for phase,(xx,yy) in enumerate(batches):
        for x,y in zip(xx,yy):
            q=gate(x);usage+=q
            comp=pi/np.sqrt(2*np.pi*var)*np.exp(-.5*(y-mu)**2/var)
            resp=q[:,None]*comp;resp/=max(resp.sum(),1e-30)
            old=mu.copy()
            centers+=.025*q[:,None]*(x-centers)
            gain=np.minimum(.25,rate*resp)
            mu+=gain*(y-old)
            var=np.clip((1-gain)*var+gain*(y-old)**2,.025,3.)
            pi=.995*pi+.005*(resp/np.maximum(q[:,None],1e-12));pi/=pi.sum(axis=1,keepdims=True)
        nll=[score(j) for j in range(3)]
        records.append(dict(seed=seed,overlap=overlap,P=P,K=K,rate=rate,phase=phase,acquisition=nll[(0,1,2,0)[phase]],old_A=nll[0],overall=float(np.mean(nll)),state_scalars=3*P+3*P*K,active_prototypes=int(np.sum(usage>1.))))
    return records

def main():
    out=Path(__file__).resolve().parents[1]/'results';out.mkdir(exist_ok=True)
    rates=(.02,.08);chosen={};rows=[]
    for overlap in OVERLAPS:
        for P in PGRID:
            for K in KGRID:
                losses=[np.mean([run(s,overlap,P,K,rate)[2]['overall'] for s in range(100,103)]) for rate in rates]
                rate=rates[int(np.argmin(losses))];chosen[(overlap,P,K)]=rate
                rows.extend(r for seed in range(200,212) for r in run(seed,overlap,P,K,rate))
    with (out/'scaling_raw.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (out/'scaling_summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['overlap','P','K','rate','state_scalars','acquisition_A','old_A_after_C','forgetting_A','overall_C','active_prototypes'])
        for (o,P,K),rate in chosen.items():
            a=[r for r in rows if r['overlap']==o and r['P']==P and r['K']==K and r['phase']==0]
            c=[r for r in rows if r['overlap']==o and r['P']==P and r['K']==K and r['phase']==2]
            w.writerow([o,P,K,rate,c[0]['state_scalars'],*[round(float(x),5) for x in (np.mean([r['old_A'] for r in a]),np.mean([r['old_A'] for r in c]),np.mean([v['old_A']-u['old_A'] for u,v in zip(a,c)]),np.mean([r['overall'] for r in c]),np.mean([r['active_prototypes'] for r in c]))]])
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(13,4.2),sharey=True)
    colors=['#2563eb','#059669','#d97706','#7c3aed'];styles=['-', '--', '-.', ':'];markers=['o','s','D','^']
    for ax,o in zip(axs,OVERLAPS):
        for idx,K in enumerate(KGRID):
            subset=sorted([r for r in csv.DictReader((out/'scaling_summary.csv').open()) if float(r['overlap'])==o and int(r['K'])==K],key=lambda r:int(r['P']))
            ax.plot([int(r['P']) for r in subset],[float(r['old_A_after_C']) for r in subset],label=f'K={K}',color=colors[idx],linestyle=styles[idx],marker=markers[idx],linewidth=2)
        ax.set_title(f'Overlap {o}');ax.set_xticks(PGRID);ax.set_xlabel('Prototype count P');ax.grid(alpha=.2)
    axs[0].set_ylabel('Old A NLL after C (lower better)');axs[-1].legend();fig.tight_layout();fig.savefig(out/'scaling.png',dpi=180);fig.savefig(out/'scaling.pdf');plt.close(fig)
if __name__=='__main__':main()
