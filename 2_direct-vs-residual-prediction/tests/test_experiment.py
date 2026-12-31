import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment import run,eval_models,world,D,P
import numpy as np
def test_shapes():
 assert world()[0].shape==(4,D,D)
def test_reproducible():
 assert run(1,.5,steps=25,checkpoints=(0,25))==run(1,.5,steps=25,checkpoints=(0,25))
def test_persistence():
 w={'persistence':None,'residual':np.zeros((D,P))}
 assert eval_models(w,*world(),n=20)['persistence']==eval_models(w,*world(),n=20)['residual']
