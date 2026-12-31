"""Reproducible figures: color=architecture, linestyle=update, marker=variant.
Original campaign data retained; no cross-campaign pooling.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'
COLORS={'mean':'#6b7280','gaussian_global':'#6b7280','prototype_point':'#2563eb','gaussian_prototype':'#059669','shared':'#d97706','prototype':'#059669','hybrid':'#0891b2','mdn2sgd':'#dc2626','mdn3sgd':'#dc2626','mdn4sgd':'#dc2626','mdn2adam':'#991b1b','mdn3adam':'#991b1b'}
STYLES={'sgd':'-','adam':'--','mean':':','gaussian_global':'-.','prototype_point':'--','gaussian_prototype':'-','prototype':'-','mdn2sgd':'-','mdn3sgd':'--','mdn4sgd':':','mdn2adam':'-.','mdn3adam':(0,(5,2,1,2))}
MARKERS={'mean':'x','gaussian_global':'D','prototype_point':'o','gaussian_prototype':'s','shared':'o','prototype':'s','hybrid':'^','mdn2sgd':'o','mdn3sgd':'s','mdn4sgd':'^','mdn2adam':'D','mdn3adam':'P'}

def read(name):
    with (ROOT/'results'/name).open() as f:return list(csv.DictReader(f))

def save(fig,name):
    fig.tight_layout();fig.savefig(OUT/(name+'.png'),dpi=220,bbox_inches='tight');fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)

def panel(ax,groups,xfield,yfield,series,styles,colors,markers):
    for label,subset in series:
        subset=sorted(subset,key=lambda r:int(r[xfield]))
        ax.plot([int(r[xfield]) for r in subset],[float(r[yfield]) for r in subset],label=label,color=colors[label],linestyle=styles[label],marker=markers[label],linewidth=2,markersize=6)
    ax.set_xticks(range(4),['A','B','C','A return']);ax.grid(alpha=.18)

def simple():
    rows=read('simple_summary.csv');fig,axs=plt.subplots(1,2,figsize=(11,4.2),sharey=True)
    names=['mean','prototype_point','gaussian_global','gaussian_prototype']
    for ax,mode in zip(axs,['unimodal','bimodal']):
        series=[(n,[r for r in rows if r['mode']==mode and r['method']==n]) for n in names]
        panel(ax,None,'phase','mse',series,STYLES,COLORS,MARKERS)
        ax.set_title(f'{mode.capitalize()} outcomes');ax.set_ylabel('Held-out point MSE (lower better)')
    axs[1].legend(fontsize=8,loc='upper right');save(fig,'01_simple_point_mse')

def matrix():
    rows=read('architecture_matrix_summary.csv');fig,axs=plt.subplots(1,3,figsize=(14,4.3),sharey=True)
    colors={};styles={};markers={}
    for a in ('shared','prototype','hybrid'):
        for opt in ('sgd','adam'):
            label=f'{a}/{opt}';colors[label]=COLORS[a];styles[label]=STYLES[opt];markers[label]=MARKERS[a] if opt=='sgd' else 'D'
    for ax,o in zip(axs,['0.0','0.5','0.9']):
        series=[(f'{a}/{opt}',[r for r in rows if r['overlap']==o and r['architecture']==a and r['optimizer']==opt]) for a in ('shared','prototype','hybrid') for opt in ('sgd','adam')]
        panel(ax,None,'phase','old_A_nll',series,styles,colors,markers);ax.set_title(f'Context overlap {o}')
    axs[0].set_ylabel('Old A NLL (lower better)');axs[-1].legend(fontsize=7,loc='best');save(fig,'02_architecture_optimizer')

def capacity():
    rows=read('capacity_summary.csv');fig,axs=plt.subplots(1,3,figsize=(14,4.3),sharey=True)
    names=['prototype','mdn2sgd','mdn3sgd','mdn4sgd','mdn2adam','mdn3adam']
    for ax,o in zip(axs,['0.0','0.5','0.9']):
        series=[(n,[r for r in rows if r['overlap']==o and r['method']==n]) for n in names]
        panel(ax,None,'phase','old_A',series,STYLES,COLORS,MARKERS);ax.set_title(f'Context overlap {o}')
    axs[0].set_ylabel('Old A NLL (lower better)');axs[-1].legend(fontsize=7,loc='best');save(fig,'03_mdn_capacity')

def retention():
    rows=read('architecture_replication_summary.csv');names=['prototype','mdn2sgd','mdn3sgd','mdn4sgd','mdn2adam','mdn3adam']
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for n in names:
        rr=sorted([r for r in rows if r['method']==n],key=lambda r:float(r['overlap']))
        xx=[float(r['overlap']) for r in rr]
        for ax,key in zip(axs,['acquisition_A','retention_A']):
            ax.plot(xx,[float(r[key]) for r in rr],label=n,color=COLORS[n],linestyle=STYLES[n],marker=MARKERS[n],linewidth=2)
    for ax,title in zip(axs,['A after acquisition','A after learning C']):
        ax.set_title(title);ax.set_xlabel('Context overlap');ax.set_ylabel('Absolute A NLL (lower better)');ax.grid(alpha=.18)
    axs[-1].legend(fontsize=8);save(fig,'04_acquisition_retention')
if __name__=='__main__':
    simple();matrix();capacity();retention()
