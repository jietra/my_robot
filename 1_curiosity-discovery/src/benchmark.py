"""Reproducible synthetic curiosity benchmark. No external ML framework."""
import argparse,csv,itertools
from pathlib import Path
import numpy as np

WORLD=np.array([[.90,.06,.02],[.95,.85,.03],[.95,.65,.02],[.65,.40,.25],[.02,.02,.02]])
A,K=WORLD.shape

def posterior(p,a,o,lik):
    z=p*(lik[a] if o else 1-lik[a]);return z/z.sum()
def entropy(p):
    p=np.maximum(p,1e-12);return float(-(p*np.log(p)).sum())
def gain(p,a,lik):
    q=float(p@lik[a]);return entropy(p)-q*entropy(posterior(p,a,1,lik))-(1-q)*entropy(posterior(p,a,0,lik))

class Model:
    def __init__(self,arch,rng):
        self.arch=arch;shape=(A,1) if arch=='single' else (A,K)
        self.s=np.ones(shape);self.f=np.ones(shape);self.prior=np.ones(K)
        if arch=='latent_em':
            self.s+=rng.uniform(0,.6,shape);self.f+=rng.uniform(0,.6,shape)
    def likelihood(self):
        p=np.clip(self.s/(self.s+self.f),.005,.995)
        return np.repeat(p,K,axis=1) if self.arch=='single' else p
    def prior_probs(self):return self.prior/self.prior.sum()
    def update(self,events,kind=None):
        if self.arch=='single':
            for a,o in events:
                if o:self.s[a,0]+=1
                else:self.f[a,0]+=1
            return
        if self.arch=='labeled':
            r=np.eye(K)[kind]
        else:
            lik=self.likelihood();lp=np.log(self.prior_probs())
            for a,o in events:lp+=np.log(lik[a] if o else 1-lik[a])
            r=np.exp(lp-lp.max());r/=r.sum()
        self.prior+=r
        for a,o in events:
            if o:self.s[a]+=r
            else:self.f[a]+=r

def choose(policy,p,lik,episode,rng):
    if policy=='uniform':return int(rng.integers(A))
    g=np.array([gain(p,a,lik) for a in range(A)])
    if policy=='greedy':return int(np.argmax(g))
    if policy=='fixed':tau=.1
    elif policy=='anneal':tau=max(.03,1.-.97*episode/300)
    elif policy=='adaptive':tau=.03+.8*entropy(p)/np.log(K)
    else:raise ValueError(policy)
    z=np.clip((g-g.max())/tau,-700,0);q=np.exp(z);q/=q.sum()
    return int(rng.choice(A,p=q))

def evaluate(model,seed,n=90,horizon=8):
    rng=np.random.default_rng(seed);lik=model.likelihood();prior=model.prior_probs();nll=[]
    for j in range(n):
        kind=j%K;actions=rng.integers(A,size=horizon)
        obs=(rng.random(horizon)<WORLD[actions,kind]).astype(int)
        lp=np.log(prior)
        for a,o in zip(actions,obs):lp+=np.log(lik[a] if o else 1-lik[a])
        m=lp.max();nll.append(-(m+np.log(np.exp(lp-m).sum()))/horizon)
    mse=min(np.mean((lik-WORLD[:,perm])**2) for perm in itertools.permutations(range(K)))
    return float(np.mean(nll)),float(mse)

def run(seed,arch,policy,episodes=300,horizon=8):
    rng=np.random.default_rng(seed+1000);m=Model(arch,rng);records=[]
    for ep in range(episodes+1):
        if ep%50==0:records.append((ep,*evaluate(m,70000+seed,horizon=horizon)))
        if ep==episodes:break
        kind=int(rng.integers(K));p=m.prior_probs();lik=m.likelihood();events=[]
        for _ in range(horizon):
            a=choose(policy,p,lik,ep,rng);o=int(rng.random()<WORLD[a,kind]);events.append((a,o))
            p=posterior(p,a,o,lik)
        m.update(events,kind if arch=='labeled' else None)
    return np.array(records)

SPECS=[('single','uniform'),('single','fixed'),('latent_em','uniform'),('latent_em','greedy'),('latent_em','fixed'),('latent_em','anneal'),('latent_em','adaptive'),('labeled','uniform'),('labeled','fixed')]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,default=10)
    ap.add_argument('--episodes',type=int,default=300);ap.add_argument('--horizon',type=int,default=8)
    ap.add_argument('--output',default='results');args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for arch,policy in SPECS:
        for seed in range(args.seeds):
            for ep,nll,mse in run(seed,arch,policy,args.episodes,args.horizon):
                rows.append((arch,policy,seed,int(ep),nll,mse))
    with (out/'benchmark.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['architecture','policy','seed','episodes','heldout_nll','parameter_mse']);w.writerows(rows)
    print('architecture/policy | final NLL | final parameter MSE')
    for arch,policy in SPECS:
        selected=np.array([(r[4],r[5]) for r in rows if r[0]==arch and r[1]==policy and r[3]==args.episodes])
        print(f'{arch}/{policy}: {selected[:,0].mean():.5f} | {selected[:,1].mean():.5f}')
if __name__=='__main__':main()
