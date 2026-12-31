import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from benchmark import fit,predict,run,environment,oracle

def test_mixture_normalization():
    rng=np.random.default_rng(7)
    y=np.r_[rng.normal(-1,.1,100),rng.normal(.8,.1,300)]
    for k in (1,2,3):
        w,mu,var=fit(y,k)
        assert np.isclose(w.sum(),1)
        assert np.all(var>0)
        assert np.isfinite(predict((w,mu,var))[1])

def test_oracle_risk():
    e=environment(1)
    assert all(oracle(e,c,0)[1]<.1 and oracle(e,c,1)[1]>.1 for c in range(4))

def test_reproducible():
    a=run(2,80,120);b=run(2,80,120)
    assert np.allclose([r['regret'] for r in a],[r['regret'] for r in b])
