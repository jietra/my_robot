"""Decision quality, safety, and predictive density quality."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
p=Path(__file__).parent
rows=list(csv.DictReader((p/'results/summary.csv').open()))
names=['point','gaussian','mixture_k2','mixture_k3']
labels=['Point','Gaussian','Mixture K=2','Mixture K=3']
fig,axs=plt.subplots(1,3,figsize=(12.5,4.2))
for ax,metric,title in zip(axs,['mean_reward','unsafe_action_rate','nll'],['Expected reward','Unsafe choice frequency','Predictive NLL']):
    items=[next((r for r in rows if r['model']==name and r['metric']==metric),None) for name in names]
    valid=[(lab,r) for lab,r in zip(labels,items) if r is not None]
    ax.bar(range(len(valid)),[float(r['mean']) for _,r in valid],color=['#5974c9','#4b9f9b','#dd9460','#936bb6'][:len(valid)])
    ax.set_xticks(range(len(valid)),[lab for lab,_ in valid],rotation=25,ha='right')
    ax.set_title(title);ax.grid(axis='y',alpha=.2)
axs[1].axhline(0,color='black',linewidth=.6)
fig.tight_layout();fig.savefig(p/'results/decision_summary.png',dpi=180)
