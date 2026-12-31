"""Render comparison using saved summary CSV."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
p=Path(__file__).parent
rows=list(csv.DictReader((p/'results/summary.csv').open()))
fig,ax=plt.subplots(figsize=(8,5))
for name,label in [('single_gaussian','Single Gaussian'),('two_component_em','Two-component Gaussian mixture')]:
    a=sorted((r for r in rows if r['model']==name and r['metric']=='nll'),key=lambda r:float(r['separation']))
    ax.errorbar([float(r['separation']) for r in a],[float(r['mean']) for r in a],yerr=[1.96*float(r['sem']) for r in a],marker='o',capsize=3,label=label)
ax.set(xlabel='Separation of outcome modes',ylabel='Held-out negative log likelihood (lower is better)',title='Distributional representation becomes valuable as modes separate')
ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(p/'results/representation_nll.png',dpi=180)
