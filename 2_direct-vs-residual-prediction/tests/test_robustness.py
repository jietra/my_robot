import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from robustness import trial

def test_identity_equivalence():
    rows=trial(0,1,.8,steps=30)
    for step in (0,25,30):
        d=next(r for r in rows if r['step']==step and r['model']=='direct_identity')
        r=next(r for r in rows if r['step']==step and r['model']=='residual')
        assert abs(d['mse_significant']-r['mse_significant'])<1e-12
