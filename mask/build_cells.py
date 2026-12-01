"""Build a submission: fixed base ordering + zero-fraud cells at a given support floor.

Usage: python build_cells.py <MIN_SUPPORT> <out_name>
Cells are predicate pairs with >= MIN_SUPPORT train rows, exactly zero frauds, and
>=100 test rows outside the published zones. Anchoring subtracts 2 in percentile space,
which puts them below every other row.
"""
import sys, itertools
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import rankdata
from zero_fraud_cell_search import ROOT, base_zone, predicate_masks, FLAGS, CATS, NUM

MIN = int(sys.argv[1])
OUT = Path(sys.argv[2])

sample = pd.read_csv(ROOT / 'data/sample_submission.csv')
ids = sample.id.to_numpy()
cols = ['id', 'is_fraud'] + NUM + CATS + FLAGS
tr = pd.read_csv(ROOT / 'data/train.csv', usecols=cols)
te = pd.read_csv(ROOT / 'data/test.csv', usecols=[c for c in cols if c != 'is_fraud'])
y = tr.is_fraud.to_numpy()
yb = y.astype(bool)
zte = base_zone(te)

preds = predicate_masks(tr, te)
labels = [p[0] for p in preds]
T = np.stack([p[1] for p in preds])
S = np.stack([p[2] for p in preds])

te_u = np.zeros(len(te), bool)
kept = 0
for i, j in itertools.combinations_with_replacement(range(len(labels)), 2):
    m = T[i] if i == j else (T[i] & T[j])
    if m.sum() < MIN or (m & yb).any():
        continue
    tm = S[i] if i == j else (S[i] & S[j])
    if (tm & ~zte).sum() < 100:
        continue
    te_u |= tm
    kept += 1
cells = te_u & ~zte

base = pd.read_csv(OUT.parent / 'chain_plus_pure_anchor.csv').set_index('id').loc[ids, 'is_fraud'].to_numpy()
U = lambda x: (rankdata(x) - .5) / len(x)
s = U(base).copy()
s[cells] -= 2.0
out = U(s)
assert out[cells].max() < out[~cells].min(), 'anchoring failed'
assert np.isfinite(out).all() and len(out) == 299984
pd.DataFrame({'id': ids, 'is_fraud': out}).to_csv(OUT, index=False, lineterminator='\n')
print(f'MIN {MIN}: cells {kept} test rows {int(cells.sum()):,} -> {OUT.name}')
