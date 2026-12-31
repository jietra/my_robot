"""Matched-input neural point MLP vs neural MDN, NumPy Adam, disjoint validation.

Both use the same one-hot context and tanh hidden layer. MDN outputs 2 learned
Gaussian components. Selection uses validation NLL for MDN and MSE for MLP.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from contextual import data, SEPARATIONS, CONTEXTS, logsumexp

HIDDEN=8

def softmax(z):
    a=z-z.max(axis=1,keepdims=True)
    a=np.exp(a)
    return a/a.sum(axis=1,keepdims=True)

class Network:
    def __init__(self,kind,seed):
        self.kind=kind
        rng=np.random.default_rng(seed)
        out=1 if kind=='point_mlp' else 6
        self.w1=rng.normal(0,.25,(CONTEXTS,HIDDEN))
        self.b1=np.zeros(HIDDEN)
        self.w2=rng.normal(0,.16,(HIDDEN,out))
        self.b2=np.zeros(out)
        self.params=[self.w1,self.b1,self.w2,self.b2]
        self.m=[np.zeros_like(p) for p in self.params]
        self.v=[np.zeros_like(p) for p in self.params]
        self.step=0
    def forward(self,c):
        x=np.eye(CONTEXTS)[c]
        h=np.tanh(x@self.w1+self.b1)
        z=h@self.w2+self.b2
        return x,h,z
    def loss_grad(self,c,y):
        x,h,z=self.forward(c)
        n=len(y)
        if self.kind=='point_mlp':
            e=z[:,0]-y
            loss=float(np.mean(e*e))
            dz=(2*e/n)[:,None]
        else:
            logits=z[:,:2]
            mu=z[:,2:4]
            lv=np.clip(z[:,4:6],-6,2)
            var=np.exp(lv)
            weight=softmax(logits)
            logcomp=np.log(weight+1e-12)-.5*(np.log(2*np.pi)+lv+(y[:,None]-mu)**2/var)
            lp=logsumexp(logcomp)
            loss=float(-lp.mean())
            resp=np.exp(logcomp-lp[:,None])
            dl=(weight-resp)/n
            dm=resp*(mu-y[:,None])/var/n
            dv=.5*resp*(1-(y[:,None]-mu)**2/var)/n
            # Zero gradient through clipped log-variance bounds.
            dv*=((z[:,4:6]>-6)&(z[:,4:6]<2))
            dz=np.concatenate([dl,dm,dv],axis=1)
        gw2=h.T@dz;gb2=dz.sum(axis=0)
        dh=(dz@self.w2.T)*(1-h*h)
        gw1=x.T@dh;gb1=dh.sum(axis=0)
        return loss,[gw1,gb1,gw2,gb2]
    def update(self,c,y,rate):
        loss,grads=self.loss_grad(c,y)
        self.step+=1
        for i,(p,g) in enumerate(zip(self.params,grads)):
            self.m[i]=.9*self.m[i]+.1*g
            self.v[i]=.999*self.v[i]+.001*g*g
            mh=self.m[i]/(1-.9**self.step)
            vh=self.v[i]/(1-.999**self.step)
            p-=rate*mh/(np.sqrt(vh)+1e-8)
        return loss
    def metrics(self,c,y):
        _,_,z=self.forward(c)
        if self.kind=='point_mlp':
            return float(np.mean((y-z[:,0])**2)),float('nan')
        logits=z[:,:2];mu=z[:,2:4];lv=np.clip(z[:,4:6],-6,2)
        weight=softmax(logits)
        pred=np.sum(weight*mu,axis=1)
        comp=np.log(weight+1e-12)-.5*(np.log(2*np.pi)+lv+(y[:,None]-mu)**2/np.exp(lv))
        return float(np.mean((y-pred)**2)),float(-logsumexp(comp).mean())
    def count(self):
        return sum(p.size for p in self.params)


def fit(kind,seed,sep,rate,epochs=120,train=900):
    c,y=data(np.random.default_rng(50000+seed),sep,train)
    model=Network(kind,seed+99)
    for _ in range(epochs):model.update(c,y,rate)
    return model


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--validation-seeds',type=int,default=4)
    ap.add_argument('--test-seeds',type=int,default=12)
    ap.add_argument('--epochs',type=int,default=120)
    ap.add_argument('--out',default='results')
    args=ap.parse_args();out=Path(args.out);out.mkdir(exist_ok=True)
    rates=(.003,.01,.03)
    validation=[];selection={}
    for kind in ('point_mlp','neural_mdn'):
        for sep in SEPARATIONS:
            scores=[]
            for rate in rates:
                vals=[]
                for seed in range(args.validation_seeds):
                    model=fit(kind,seed,sep,rate,args.epochs)
                    c,y=data(np.random.default_rng(100000+seed),sep,1200)
                    mse,nll=model.metrics(c,y)
                    vals.append(mse if kind=='point_mlp' else nll)
                score=float(np.mean(vals));scores.append((score,rate))
                validation.append(dict(model=kind,separation=sep,rate=rate,validation_score=score))
            selection[kind,sep]=min(scores)[1]
    with (out/'neural_validation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,validation[0].keys());w.writeheader();w.writerows(validation)
    rows=[]
    for kind in ('point_mlp','neural_mdn'):
        for sep in SEPARATIONS:
            rate=selection[kind,sep]
            for i in range(args.test_seeds):
                seed=1000+i
                model=fit(kind,seed,sep,rate,args.epochs)
                c,y=data(np.random.default_rng(200000+seed),sep,1200)
                mse,nll=model.metrics(c,y)
                rows.append(dict(model=kind,separation=sep,seed=seed,rate=rate,mse=mse,nll=nll,parameters=model.count()))
    with (out/'neural_raw.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    summary=[]
    for kind in ('point_mlp','neural_mdn'):
        for sep in SEPARATIONS:
            for metric in ('mse','nll'):
                vals=np.array([r[metric] for r in rows if r['model']==kind and r['separation']==sep]);vals=vals[np.isfinite(vals)]
                if len(vals):summary.append(dict(model=kind,separation=sep,metric=metric,mean=float(vals.mean()),sem=float(vals.std(ddof=1)/np.sqrt(len(vals)))))
    with (out/'neural_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,summary[0].keys());w.writeheader();w.writerows(summary)
    for r in summary:print(r)
if __name__=='__main__':main()
