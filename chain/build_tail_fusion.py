"""Tail-selective probability fusion (kalidenaiarys recipe) applied to our best ordering.

Their insight: a parked rank base is compressed to [0.90, 1.00] in the top tail, where AUC is
decided, while calibrated probabilities keep a wide span there. Mixing 0.72*rank + 0.28*probability
therefore preserves the global ordering (probabilities are near zero for almost every row) and only
re-ranks inside the tail.

Their two donors total 0.28 weight; our m34 pack (test_prob, median 0.0013, p99 0.39) supplies that
weight alone. The zero-fraud floor is re-applied after the blend.

Usage: python build_tail_fusion.py <base_csv> <w_prob> <out_name>
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import rankdata

BASE = sys.argv[1]
W = float(sys.argv[2])
OUT = Path(sys.argv[3])

ROOT = Path('/home/ahmednour/kaggle-fraud-research')
HOME = Path.home() / '.hermes/cache/scratch'
ids = pd.read_csv(ROOT / 'data/sample_submission.csv').id.to_numpy()
U = lambda x: (rankdata(x) - .5) / len(x)

best = U(pd.read_csv(ROOT / 'research/goodpjw_realmlp/results' / BASE)
         .set_index('id').loc[ids, 'is_fraud'].to_numpy())
with np.load(HOME / 'pack34/monya1_34m_lm_stack.npz') as d:
    prob = d['test_prob'].astype(float)

blended = (1 - W) * best + W * prob
print(f'corr(rank, prob) {np.corrcoef(rankdata(best), rankdata(prob))[0,1]:.6f}', flush=True)

# the parked rows must stay below everything: identify them as the current bottom block
parked = best < 0.1121
print(f'parked rows {int(parked.sum()):,}', flush=True)
out = U(blended)
out[parked] -= 2.0
out = U(out)
assert out[parked].max() < out[~parked].min(), 'floor violated'
assert np.isfinite(out).all() and len(out) == len(ids)
pd.DataFrame({'id': ids, 'is_fraud': out}).to_csv(OUT, index=False, lineterminator='\n')
print(f'w={W} -> {OUT.name}')
