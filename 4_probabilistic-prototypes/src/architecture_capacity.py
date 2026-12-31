"""MDN capacity and optimizer sensitivity against learned probabilistic prototypes."""
import csv
from pathlib import Path
import numpy as np
from previous_pilot import world,density
D=3

def softmax(z):
    z=z-np.max(z);e=np.exp(z);return e/e.sum()

def run(seed,overlap,method,lr=.01,steps=70):
    centers,streams,probes=world(seed,overlap,steps)
    rng=np.random.default_rng(seed+765)
    if method.startswith('mdn'):
        k=int(method[3]);opt='adam' if method.endswith('adam') else 'sgd'
        logits=np.zeros((k,D+1));means=np.zeros((k,D+1));means[:,0]=np.linspace(-.8,.8,k)
        logs=np.full(k,np.log(.55));base=k*(2*(D+1)+1)
        m=np.zeros(base);v=np.zeros(base);t=0
        state=base*(3 if opt=='adam' else 1)
    else:
        centers=rng.normal(0,.25,(3,D));mu=np.tile([-.65,.65],(3,1)).astype(float)
        var=np.full((3,2),.3);weights=np.full((3,2),.5);state=27 # 9 centers + 18 mixture parameters
    def predict(x,y):
        if method.startswith('mdn'):
            f=np.r_[1.,x];pi=softmax(logits@f);mm=means@f;vv=np.exp(2*np.clip(logs,-2.5,1.5))
            return density(y,mm,vv,pi)[0]
        q=np.exp(-np.sum((centers-x)**2,axis=1)/.16);q/=q.sum()+1e-30
        return max(sum(q[j]*density(y,mu[j],var[j],weights[j])[0] for j in range(3)),1e-30)
    def score(j):
        xx,yy=probes[j];return float(np.mean([-np.log(predict(x,y)) for x,y in zip(xx,yy)]))
    records=[]
    for phase,(xx,yy) in enumerate(streams):
        for x,y in zip(xx,yy):
            if method.startswith('mdn'):
                f=np.r_[1.,x];pi=softmax(logits@f);mm=means@f;vv=np.exp(2*np.clip(logs,-2.5,1.5))
                _,terms=density(y,mm,vv,pi);r=terms/(terms.sum()+1e-30)
                g=np.r_[((pi-r)[:,None]*f).ravel(),((r*(mm-y)/vv)[:,None]*f).ravel(),r*(1-(y-mm)**2/vv)]
                g=np.clip(g,-5,5);t+=1
                if opt=='adam':
                    m=.9*m+.1*g;v=.999*v+.001*g*g
                    delta=lr*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
                else:delta=lr*g
                a=k*(D+1);logits-=delta[:a].reshape(k,D+1)
                means-=delta[a:2*a].reshape(k,D+1)
                logs=np.clip(logs-delta[2*a:],-2.5,1.5)
            else:
                q=np.exp(-np.sum((centers-x)**2,axis=1)/.16);q/=q.sum()+1e-30
                like=np.array([density(y,mu[j],var[j],weights[j])[1] for j in range(3)])
                r=q[:,None]*like;r/=r.sum()+1e-30;old=mu.copy()
                for j in range(3):
                    centers[j]+=.03*q[j]*(x-centers[j])
                    for c in range(2):
                        gain=min(.25,lr*r[j,c]);mu[j,c]+=gain*(y-old[j,c])
                        var[j,c]=np.clip((1-gain)*var[j,c]+gain*(y-old[j,c])**2,.025,3)
                        weights[j,c]=.995*weights[j,c]+.005*r[j,c]/max(q[j],1e-10)
                    weights[j]/=weights[j].sum()
        scores=[score(j) for j in range(3)]
        records.append(dict(seed=seed,overlap=overlap,method=method,phase=phase,acquisition=scores[(0,1,2,0)[phase]],old_A=scores[0],overall=float(np.mean(scores)),state_scalars=state))
    return records

def main():
    out=Path(__file__).parent/'results';out.mkdir(exist_ok=True)
    methods=('prototype','mdn2sgd','mdn3sgd','mdn4sgd','mdn2adam','mdn3adam')
    rates=(.003,.01,.03);rows=[];chosen={}
    for overlap in (0.,.5,.9):
        for method in methods:
            val=[np.mean([run(s,overlap,method,rate)[2]['overall'] for s in range(100,104)]) for rate in rates]
            rate=rates[int(np.argmin(val))];chosen[(overlap,method)]=rate
            rows.extend(r for seed in range(200,212) for r in run(seed,overlap,method,rate))
    with (out/'raw.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['overlap','method','rate','phase','acquisition','old_A','overall','state_scalars'])
        for (o,method),rate in chosen.items():
            for phase in range(4):
                z=[r for r in rows if r['overlap']==o and r['method']==method and r['phase']==phase]
                w.writerow([o,method,rate,phase,*[round(float(np.mean([r[k] for r in z])),5) for k in ('acquisition','old_A','overall')],z[0]['state_scalars']])
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,o in zip(axs,(0.,.5,.9)):
        for method in methods:
            ax.plot(range(4),[np.mean([r['old_A'] for r in rows if r['overlap']==o and r['method']==method and r['phase']==p]) for p in range(4)],marker='o',label=method)
        ax.set_title(f'Overlap {o}');ax.set_xticks(range(4),['A','B','C','A return']);ax.grid(alpha=.2)
    axs[0].set_ylabel('Old A NLL');axs[-1].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'capacity.png',dpi=160)
if __name__=='__main__':main()
