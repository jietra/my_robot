"""Two complementary metrics: common MSE and probabilistic NLL."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
p=Path(__file__).parent
rows=list(csv.DictReader((p/'results/neural_summary.csv').open()))
ctx=list(csv.DictReader((p/'results/contextual_summary.csv').open()))
fig,axs=plt.subplots(1,2,figsize=(11.5,4.6))
for name,label in [('point_mlp','Point MLP'),('neural_mdn','Neural MDN')]:
    a=sorted((r for r in rows if r['model']==name and r['metric']=='mse'),key=lambda r:float(r['separation']))
    axs[0].errorbar([float(r['separation']) for r in a],[float(r['mean']) for r in a],yerr=[1.96*float(r['sem']) for r in a],marker='o',capsize=3,label=label)
for name,label in [('gaussian','Single Gaussian'),('mixture','Gaussian mixture')]:
    a=sorted((r for r in ctx if r['model']==name and r['metric']=='nll'),key=lambda r:float(r['separation']))
    axs[1].errorbar([float(r['separation']) for r in a],[float(r['mean']) for r in a],yerr=[1.96*float(r['sem']) for r in a],marker='o',capsize=3,label=label)
a=sorted((r for r in rows if r['model']=='neural_mdn' and r['metric']=='nll'),key=lambda r:float(r['separation']))
axs[1].errorbar([float(r['separation']) for r in a],[float(r['mean']) for r in a],yerr=[1.96*float(r['sem']) for r in a],marker='s',capsize=3,label='Neural MDN')
axs[0].set(title='Point prediction quality',xlabel='Mode separation',ylabel='Held-out MSE (lower better)')
axs[1].set(title='Distribution quality',xlabel='Mode separation',ylabel='Held-out NLL (lower better)')
for ax in axs:ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(p/'results/neural_controls.png',dpi=180)
