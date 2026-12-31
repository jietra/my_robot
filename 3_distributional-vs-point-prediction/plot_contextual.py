"""Plot contextual conditional representation experiment."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
p=Path(__file__).parent
rows=list(csv.DictReader((p/'results/contextual_summary.csv').open()))
fig,ax=plt.subplots(figsize=(8.5,5.4))
for name,label in [('gaussian','Single Gaussian (learned variance)'),('mixture','Two-component mixture (learned variances)')]:
    a=sorted((r for r in rows if r['model']==name and r['metric']=='nll'),key=lambda r:float(r['separation']))
    ax.errorbar([float(r['separation']) for r in a],[float(r['mean']) for r in a],yerr=[1.96*float(r['sem']) for r in a],marker='o',capsize=3,label=label)
ax.set(xlabel='Outcome mode separation',ylabel='Held-out NLL (lower is better)',title='Conditional representation: three contexts, variances learned')
ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(p/'results/contextual_nll.png',dpi=170)
