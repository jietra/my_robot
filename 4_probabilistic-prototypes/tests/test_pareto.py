import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pareto import run
import numpy as np

def test_reproducible():
    assert run(2,.5,'proto',3,2)==run(2,.5,'proto',3,2)

def test_finite_models():
    for args in [('proto',3,2),('proto',6,2),('mdn',2,0),('mdn',8,0)]:
        assert np.isfinite([r['overall'] for r in run(3,.9,*args)]).all()

def test_state_count():
    assert run(1,0,'proto',3,2)[0]['state_scalars']==27
    assert run(1,0,'mdn',3,0)[0]['state_scalars']==27
