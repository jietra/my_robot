import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import Point, Mixture, Gaussian, run
import numpy as np

def test_point_mean():
    m=Point()
    for x in (1.,2.,3.):m.update(x)
    assert np.isclose(m.predict(),2.)

def test_density_finite():
    for cls in (Gaussian,Mixture):
        m=cls()
        for x in np.linspace(-1,1,100):m.update(x)
        assert np.isfinite(m.nll(.3))

def test_reproducible():
    assert np.allclose([r['mse'] for r in run(7,.7,100,200)], [r['mse'] for r in run(7,.7,100,200)])
