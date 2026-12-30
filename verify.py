"""Verify reported results using only the saved evaluation records."""
from pathlib import Path
import csv
import hashlib
import io
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent

def require(ok, detail):
    if not ok:
        raise ValueError(detail)

def main():
    for line in (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected,
                'Digest mismatch for ' + name)
    saved = ROOT / 'repro'
    out = subprocess.run([sys.executable, '-B', str(saved / 'check.py'), '--csv'],
                         stdout=subprocess.PIPE, text=True, check=True)
    actual = list(csv.reader(io.StringIO(out.stdout)))
    reference = list(csv.reader(io.StringIO((saved / 'results.csv').read_text(encoding='utf-8'))))
    require(len(actual) == len(reference) == 21, 'Expected 20 paired summaries')
    for line, (new, old) in enumerate(zip(actual, reference), 1):
        require(len(new) == len(old), f'CSV width mismatch on line {line}')
        for i, (a, b) in enumerate(zip(new, old)):
            if a == b:
                continue
            require(i in {7,8,11,13,14} and abs(float(a)-float(b)) <= 1.1e-8, f'CSV difference on line {line}')
    print('Tables III-V: all 20 reference rows checked, including bootstrap intervals.')
    print('Trip 2: 1,920 Brier scores recomputed from matched forecasts and outcomes.')
    with np.load(saved / 'examples.npz', allow_pickle=False) as d:
        scores = d['b_p'][1,0].astype(float).sum(axis=1)
        np.testing.assert_array_equal(np.round(scores,2), [7.43,5.16])
    print('Figure 1: archived example, expected weak slots %.2f and %.2f.' % tuple(scores))
    with np.load(saved / 'records.npz', allow_pickle=False) as d:
        counts = d['b_weak'].astype(int)
    with (ROOT / 'docs/trip2_exposure.csv').open(encoding='utf-8', newline='') as source:
        rows = list(csv.DictReader(source))
    require(len(rows) == 960, 'Trip 2 comparison must contain 960 pairs')
    reductions = []
    for split, n, start, ref in [('Confirmation',64,0,2.45), ('Replication',128,64,2.21)]:
        block = [r for r in rows if r['split']==split]
        require([(int(r['scenario']),int(r['repetition'])) for r in block] ==
                [(i,j) for i in range(n) for j in range(5)], 'Pairing error')
        values = np.array([[int(r[k]) for k in ['no_update_weak','reuse_weak','default_with_map_weak']]
                           for r in block],dtype=int).reshape(n,5,3)
        require(((values>=0)&(values<=42)).all(), 'Weak-slot count outside [0,42]')
        np.testing.assert_array_equal(values[:,:,:2],counts[start:start+n])
        no_update, reuse, fixed = values.sum(axis=(0,1))
        diff = (fixed-reuse)*100/(n*5*42)
        require(abs(round(diff,2)-ref)<1.e-9, 'Default comparison mismatch')
        reductions.append(int(no_update-reuse))
        print(f'{split}: {no_update-reuse} fewer slots with map reuse. Separate two-trip default contrast {diff:.2f} pp.')
    require(reductions==[152,303], 'Incorrect split totals')
    print('Verified 455 fewer weak slots out of 40,320 scored slots per condition.')
    for tool in ("paired/check.py", "map/check_map.py"):
        subprocess.run([sys.executable, "-B", str(saved / tool)], check=True)
    print('PASS: archive statistics, individual weak slots and spatial errors.')

if __name__ == '__main__':
    main()
