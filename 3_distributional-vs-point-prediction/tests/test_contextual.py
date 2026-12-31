import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from contextual import fit_mixture, fit_gaussian, run

def test_variances_learned():
    y=np.random.default_rng(12).normal(0,.2,400)
    w,mu,var=fit_mixture(y)
    assert np.isclose(w.sum(),1)
    assert np.all(var>0)
    assert np.isfinite(mu).all()

def test_gaussian_fit():
    m,v=fit_gaussian(np.array([1.,3.]))
    assert m==2 and v==1

def test_contextual_determinism():
    a=run(3,.55,180,200);b=run(3,.55,180,200)
    assert np.allclose([x['mse'] for x in a],[x['mse'] for x in b])
