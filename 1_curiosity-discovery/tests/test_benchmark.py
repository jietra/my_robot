import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from benchmark import Model,run,posterior,gain

def test_posterior_normalization():
    m=Model('latent_em',np.random.default_rng(2));p=posterior(np.ones(3)/3,2,1,m.likelihood())
    assert np.isclose(p.sum(),1) and np.all(p>=0)

def test_online_learning():
    m=Model('single',np.random.default_rng(2));before=m.likelihood().copy()
    m.update([(0,1),(0,1)])
    assert m.likelihood()[0,0]>before[0,0]

def test_deterministic_seed():
    assert np.array_equal(run(3,'latent_em','fixed',50,6),run(3,'latent_em','fixed',50,6))

def test_information_gain():
    m=Model('labeled',np.random.default_rng(2));p=np.ones(3)/3
    assert gain(p,1,m.likelihood())>=0
