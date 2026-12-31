import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from neural import Network

def test_neural_gradients_finite():
    for kind in ('point_mlp','neural_mdn'):
        m=Network(kind,7)
        c=np.array([0,1,2,0]);y=np.array([-.2,.1,.4,.3])
        loss,grad=m.loss_grad(c,y)
        assert np.isfinite(loss)
        assert all(np.isfinite(g).all() for g in grad)
        m.update(c,y,.01)
        assert np.isfinite(m.metrics(c,y)[0])

def test_neural_reproducible():
    a=Network('neural_mdn',9);b=Network('neural_mdn',9)
    assert all(np.array_equal(x,y) for x,y in zip(a.params,b.params))
