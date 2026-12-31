"""Multi-world robustness and initialization-control benchmark."""
import csv
from pathlib import Path
import numpy as np
from experiment import D,P,RATIOS,world,sample,features

def trial(world_id,seed,idle,steps=1000,lr=.055):
    mats,offsets=world(2026+world_id)
    rng=np.random.default_rng(seed+100000*world_id)
    w={name:np.zeros((D,P)) for name in ('direct_zero','direct_identity','residual')}
    w['direct_identity'][:,:D]=np.eye(D)
    checks=(0,25,100,300,steps)
    result=[]
    for t in range(steps+1):
        if t in checks:
            erng=np.random.default_rng(80000+world_id*100+seed)
            errs={name:[0.,0.,0.,0.] for name in w}
            for j in range(400):
                x,a,y,d=sample(erng,mats,offsets,action=j%4)
                z=features(x,a)
                mask=np.abs(d)>=.05
                for name,weights in w.items():
                    pred=weights@z+(x if name=='residual' else 0)
                    e=(pred-y)**2
                    errs[name][0]+=e[mask].sum();errs[name][1]+=mask.sum()
                    errs[name][2]+=e[~mask].sum();errs[name][3]+=(~mask).sum()
            for name,(es,ns,em,nm) in errs.items():
                result.append(dict(world=world_id,seed=seed,idle=idle,step=t,model=name,mse_significant=es/ns,mse_small=em/nm))
        if t==steps:break
        x,a,y,d=sample(rng,mats,offsets,idle=idle)
        z=features(x,a)
        for name,weights in w.items():
            target=d if name=='residual' else y
            weights+=lr*np.outer(target-weights@z,z)/(1+z@z)
    return result

def main():
    rows=[r for wi in range(6) for seed in range(12) for idle in RATIOS for r in trial(wi,seed,idle)]
    out=Path('results');out.mkdir(exist_ok=True)
    with (out/'robustness.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for idle in RATIOS:
        selected=[r for r in rows if r['idle']==idle and r['step']==1000]
        print('idle',idle)
        for name in ('direct_zero','direct_identity','residual'):
            vals=np.array([r['mse_significant'] for r in selected if r['model']==name]);print(name,vals.mean(),vals.std(ddof=1)/np.sqrt(len(vals)))
        a=np.array([r['mse_significant'] for r in selected if r['model']=='direct_identity'])
        b=np.array([r['mse_significant'] for r in selected if r['model']=='residual'])
        print('identity vs residual max abs diff',np.max(np.abs(a-b)))
if __name__=='__main__':main()
