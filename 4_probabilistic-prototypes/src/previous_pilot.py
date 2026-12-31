"""Architecture screen: shared mixture, prototype mixture, and synaptic-trace prototype.
The last is HEG-inspired ONLY, not a faithful Tan-HEG implementation.
"""
import csv
from pathlib import Path
import numpy as np
ARCHS=('shared','prototype','trace_prototype')
K=2; D=3

def world(seed,overlap,steps=120):
    rng=np.random.default_rng(seed)
    centers=(1-overlap)*np.eye(D)+overlap*np.ones((D,D))/D
    streams=[]
    for j in (0,1,2,0):
        x=centers[j]+rng.normal(0,.17,(steps,D))
        sign=rng.choice([-1,1],steps)
        y=.35*j+sign*(.85+.25*j)+rng.normal(0,.20,steps)
        streams.append((x,y))
    probes=[];pr=np.random.default_rng(seed+100000)
    for j in range(3):
        x=centers[j]+pr.normal(0,.17,(150,D))
        y=.35*j+pr.choice([-1,1],150)*(.85+.25*j)+pr.normal(0,.20,150)
        probes.append((x,y))
    return centers,streams,probes

def gate(x,c):
    z=-np.sum((c-x)**2,axis=1)/.16;z-=max(z)
    q=np.exp(z);return q/q.sum()

def density(y,means,vars,weights):
    terms=weights/np.sqrt(2*np.pi*vars)*np.exp(-.5*(y-means)**2/vars)
    return max(float(np.sum(terms)),1e-30),terms

def run(seed,overlap,arch,rate=.12,steps=120):
    centers,streams,probes=world(seed,overlap,steps)
    groups=1 if arch=='shared' else 3
    means=np.tile(np.array([-.65,.65]),(groups,1)).astype(float)
    var=np.full((groups,K),.3);weight=np.full((groups,K),.5)
    trace=np.zeros((groups,K))
    def nll(j):
        xx,yy=probes[j];scores=[]
        for x,y in zip(xx,yy):
            q=np.ones(1) if groups==1 else gate(x,centers)
            dens=sum(q[g]*density(y,means[g],var[g],weight[g])[0] for g in range(groups))
            scores.append(-np.log(max(dens,1e-30)))
        return float(np.mean(scores))
    rows=[]
    for phase,(xx,yy) in enumerate(streams):
        for x,y in zip(xx,yy):
            q=np.ones(1) if groups==1 else gate(x,centers)
            likelihood=np.array([density(y,means[g],var[g],weight[g])[1] for g in range(groups)])
            resp=q[:,None]*likelihood;resp/=max(resp.sum(),1e-30)
            old=means.copy()
            for g in range(groups):
                for k in range(K):
                    r=resp[g,k]
                    # Trace normalization is a local responsibility heuristic, not HEG geometry.
                    if arch=='trace_prototype':
                        trace[g,k]=.98*trace[g,k]+.02*r
                        gain=rate*r/(.15+trace[g,k])
                    else:gain=rate*r
                    gain=min(gain,.25)
                    means[g,k]+=gain*(y-old[g,k])
                    var[g,k]=np.clip((1-gain)*var[g,k]+gain*(y-old[g,k])**2,.025,3.)
                    weight[g,k]=.995*weight[g,k]+.005*(r/max(q[g],1e-10))
                weight[g]/=weight[g].sum()
        scores=[nll(j) for j in range(3)]
        state=groups*(K*3)+(groups*K if arch=='trace_prototype' else 0)+(9 if groups>1 else 0)
        rows.append(dict(seed=seed,overlap=overlap,arch=arch,phase=phase,acquisition=scores[(0,1,2,0)[phase]],old_A=scores[0],overall=float(np.mean(scores)),state_scalars=state))
    return rows

def main():
    out=Path(__file__).parent/'results';out.mkdir(exist_ok=True)
    rates=(.01,.03,.08,.15)
    selected={};rows=[]
    for o in (0.,.5,.9):
        for a in ARCHS:
            losses=[np.mean([run(s,o,a,rate)[2]['overall'] for s in range(100,106)]) for rate in rates]
            rate=rates[int(np.argmin(losses))];selected[(o,a)]=rate
            rows.extend(v for s in range(200,236) for v in run(s,o,a,rate))
    with (out/'raw.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['overlap','architecture','rate','phase','acquisition_nll','old_A_nll','overall_nll','state_scalars'])
        for (o,a),rate in selected.items():
            for p in range(4):
                z=[r for r in rows if r['overlap']==o and r['arch']==a and r['phase']==p]
                w.writerow([o,a,rate,p,*[round(float(np.mean([r[k] for r in z])),5) for k in ('acquisition','old_A','overall')],z[0]['state_scalars']])
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    for ax,o in zip(axs,(0.,.5,.9)):
        for a in ARCHS:
            ax.plot(range(4),[np.mean([r['old_A'] for r in rows if r['overlap']==o and r['arch']==a and r['phase']==p]) for p in range(4)],marker='o',label=a)
        ax.set_title(f'Overlap {o}');ax.set_xticks(range(4),['A','B','C','A return']);ax.grid(alpha=.2)
    axs[0].set_ylabel('Old A NLL (lower better)');axs[-1].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160)
if __name__=='__main__':main()
