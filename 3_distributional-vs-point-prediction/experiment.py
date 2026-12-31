"""Controlled point versus distributional prediction; synthetic data, no replay."""
import argparse
import csv
from pathlib import Path
import numpy as np

SIGMA = 0.15
SEPARATIONS = (0.0, 0.3, 0.7, 1.2)


def logsumexp(a):
    m = np.max(a)
    return m + np.log(np.exp(a - m).sum())


def generate(rng, separation, n):
    sign = rng.choice([-1., 1.], size=n)
    return sign * separation + rng.normal(0, SIGMA, size=n)


class Point:
    """Online sample mean; optimal constant point predictor under squared loss."""
    def __init__(self):
        self.n = 0
        self.mean = 0.
    def update(self, y):
        self.n += 1
        self.mean += (y - self.mean) / self.n
    def predict(self):
        return self.mean


class Gaussian:
    """Online maximum-likelihood single Gaussian using streaming moments."""
    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0., 0.
    def update(self, y):
        self.n += 1
        delta = y - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (y - self.mean)
    def predict(self):
        return self.mean
    def nll(self, y):
        var = max(self.m2 / max(self.n, 1), 1e-4)
        return 0.5 * (np.log(2 * np.pi * var) + (y - self.mean)**2 / var)


class Mixture:
    """Two-Gaussian online EM with fixed known observation noise (explicit assumption)."""
    def __init__(self):
        self.mu = np.array([-.4, .4])
        self.mass = np.array([.5, .5])
        self.count = np.ones(2) * 2.
        self.step = 0
    def update(self, y):
        logp = np.log(self.mass + 1e-12) - .5 * (y-self.mu)**2 / SIGMA**2
        logp -= logsumexp(logp)
        r = np.exp(logp)
        self.step += 1
        # Decreasing global step, local responsibility-normalized component update.
        eta = min(.08, 2. / (self.step**.65))
        self.mass = (1-eta)*self.mass + eta*r
        self.mu += eta*r*(y-self.mu)/(self.mass+1e-8)
    def predict(self):
        return float(self.mass @ self.mu)
    def nll(self, y):
        terms = np.log(self.mass+1e-12)-.5*np.log(2*np.pi*SIGMA**2)-.5*(y-self.mu)**2/SIGMA**2
        return -logsumexp(terms)


def run(seed, separation, train=1000, test=2000):
    rng = np.random.default_rng(seed)
    ys = generate(rng, separation, train)
    held = generate(np.random.default_rng(seed+1000000), separation, test)
    models = {'point_mean': Point(), 'single_gaussian': Gaussian(), 'two_component_em': Mixture()}
    for y in ys:
        for model in models.values():
            model.update(y)
    out = []
    for name, model in models.items():
        pred = model.predict()
        row = {'seed': seed, 'separation': separation, 'model': name,
               'mse': float(np.mean((held-pred)**2)),
               'nll': float(np.mean([model.nll(y) for y in held])) if name != 'point_mean' else float('nan'),
               'mean_error': abs(pred), 'parameters': {'point_mean':1,'single_gaussian':2,'two_component_em':4}[name]}
        out.append(row)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=30)
    parser.add_argument('--train', type=int, default=1000)
    parser.add_argument('--test', type=int, default=2000)
    parser.add_argument('--out', default='results')
    args = parser.parse_args()
    rows = [r for sep in SEPARATIONS for seed in range(args.seeds) for r in run(seed, sep, args.train, args.test)]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with (out/'raw.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    summary = []
    for sep in SEPARATIONS:
        for model in ('point_mean','single_gaussian','two_component_em'):
            subset = [r for r in rows if r['separation']==sep and r['model']==model]
            for metric in ('mse','nll','mean_error'):
                vals = np.array([r[metric] for r in subset]); vals = vals[np.isfinite(vals)]
                if len(vals):
                    summary.append(dict(separation=sep,model=model,metric=metric,mean=float(vals.mean()),sem=float(vals.std(ddof=1)/np.sqrt(len(vals)))))
    with (out/'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, summary[0].keys()); w.writeheader(); w.writerows(summary)
    for r in summary:
        if r['metric']=='nll': print(r)
    return summary

if __name__=='__main__': main()
