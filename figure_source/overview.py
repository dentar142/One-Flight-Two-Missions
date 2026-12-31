"""Render the method diagram using archived radio data."""
import json,tempfile
from pathlib import Path
import numpy as np
from render import print_page
def overview(out=None):
    root=Path(__file__).resolve().parent
    if out is None:
        out=root.parent/'runs'/'figures'
    out.mkdir(parents=True, exist_ok=True)
    with np.load(root.parent/'repro/examples.npz',allow_pickle=False) as f:
        ex=dict(prior=f['b_powers0'].tolist(),mean=f['b_powers1'].tolist(),
                support=f['b_first'][:30].tolist(),probabilities=f['b_p'][1,0].tolist())
    assert sum(ex['probabilities'][0])>sum(ex['probabilities'][1])
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'architecture.html'
        p.write_text((root/p.name).read_text().replace('EXAMPLE_JSON',json.dumps(ex)))
        print_page(p,out/'architecture_nature_style.pdf',root/'fonts')
if __name__=='__main__': overview()
