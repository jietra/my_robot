"""Stage 1: matched point and probabilistic baselines, continual A-B-C-A.
No claim that probabilistic predictions have lower point MSE.
"""
import csv
from pathlib import Path
import numpy as np
METHODS=('mean','prototype_point','gaussian_global','gaussian_prototype')

def run(seed,method,mode='bimodal',steps=120):
    rng=np.random.default_rng(seed)
    centers=np.eye(3)
    count=np.zeros(3);mean=np.zeros(3);m2=np.zeros(3)
    probes=[];pr=np.random.default_rng(seed+100000)
    for j in range(3):
        yy=[]
        for _ in range(150):
            if mode=='bimodal':y=.3*j+pr.choice([-1,1])*(.8+.25*j)+.18*pr.normal()
            else:y=.3*j+.18*pr.normal()
            yy.append(y)
        probes.append(np.array(yy))
    rows=[]
    for phase,j in enumerate((0,1,2,0)):
        for _ in range(steps):
            y=.3*j+(rng.choice([-1,1])*(.8+.25*j) if mode=='bimodal' else 0)+.18*rng.normal()
            k=0 if method in ('mean','gaussian_global') else j
            count[k]+=1;delta=y-mean[k];mean[k]+=delta/count[k];m2[k]+=delta*(y-mean[k])
        mse=[];nll=[]
        for q,yy in enumerate(probes):
            k=0 if method in ('mean','gaussian_global') else q
            mse.extend((yy-mean[k])**2)
            if method.startswith('gaussian'):
                var=max(.025,m2[k]/max(count[k],1))
                nll.extend(.5*np.log(2*np.pi*var)+.5*(yy-mean[k])**2/var)
        rows.append(dict(seed=seed,mode=mode,method=method,phase=phase,mse=float(np.mean(mse)),nll=float(np.mean(nll)) if nll else np.nan,old_A_mse=float(np.mean((probes[0]-mean[0])**2)),state_scalars=2 if method in ('gaussian_global',) else 1 if method=='mean' else 6 if method=='gaussian_prototype' else 3))
    return rows

def main():
    out=Path(__file__).resolve().parents[1]/'results';out.mkdir(exist_ok=True)
    rows=[r for seed in range(40) for mode in ('unimodal','bimodal') for method in METHODS for r in run(seed,method,mode)]
    with (out/'stage1_raw.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (out/'stage1_summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['mode','method','phase','mse','nll','old_A_mse','state_scalars'])
        for mode in ('unimodal','bimodal'):
            for method in METHODS:
                for phase in range(4):
                    z=[r for r in rows if r['mode']==mode and r['method']==method and r['phase']==phase]
                    w.writerow([mode,method,phase,*[round(float(np.mean([r[k] for r in z])),5) for k in ('mse','nll','old_A_mse')],z[0]['state_scalars']])
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,mode in zip(axs,('unimodal','bimodal')):
        for method in METHODS:
            ax.plot(range(4),[np.mean([r['mse'] for r in rows if r['mode']==mode and r['method']==method and r['phase']==p]) for p in range(4)],marker='o',label=method)
        ax.set_title(mode);ax.set_xticks(range(4),['A','B','C','A return']);ax.set_ylabel('Held-out point MSE');ax.grid(alpha=.2)
    axs[-1].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'stage1.png',dpi=160)
if __name__=='__main__':main()
