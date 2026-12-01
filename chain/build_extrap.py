"""Build a chain extrapolation candidate at an arbitrary multiplier, plus the proven masks.

    v = U( L(AG) + m * clip99( L(AG) - L(AC) ) )

AG and AC are SHA-verified donors from goodpjw2008's board-model notebook. The published top
cluster sits at m = 1.50; m above that is the unexplored direction. Then apply the pure
zero-fraud anchor and the support>=750 cell block.

Usage: python build_extrap.py <m> <out_name>
"""
import sys, itertools
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import rankdata
from scipy.special import logit
from zero_fraud_cell_search import ROOT, base_zone, predicate_masks, FLAGS, CATS, NUM

M = float(sys.argv[1])
OUT = Path(sys.argv[2])
AG = Path.home() / '.hermes/cache/scratch/ag/submission.csv'
AC = Path.home() / '.hermes/cache/scratch/ag/submission_step_ac.csv'

sample = pd.read_csv(ROOT / 'data/sample_submission.csv')
ids = sample.id.to_numpy()


def load(p):
    d = pd.read_csv(p)
    assert np.array_equal(d.id.to_numpy(), ids), p
    return d.set_index('id').loc[ids, 'is_fraud'].to_numpy()


U = lambda x: (rankdata(x) - .5) / len(x)
L = lambda x: logit(np.clip(U(x), 1e-6, 1 - 1e-6))

lag, lac = L(load(AG)), L(load(AC))
gap = lag - lac
cap = np.quantile(np.abs(gap), .99)
base = U(lag + M * np.clip(gap, -cap, cap))

cols = ['id', 'is_fraud'] + NUM + CATS + FLAGS
tr = pd.read_csv(ROOT / 'data/train.csv', usecols=cols)
te = pd.read_csv(ROOT / 'data/test.csv', usecols=[c for c in cols if c != 'is_fraud'])
y = tr.is_fraud.to_numpy()
yb = y.astype(bool)
zte = base_zone(te)

C = ['velocity_score', 'merchant_risk_score', 'cvv_retry_count', 'prior_disputes',
     'is_new_merchant', 'is_foreign_transaction', 'used_vpn', 'ip_country_mismatch',
     'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']


def clean(d):
    return ((d.cvv_retry_count == 0) & (d.prior_disputes == 0)
            & ~d[C[4:]].astype(bool).any(axis=1))


v, r, c = te.velocity_score, te.merchant_risk_score, clean(te)
pure = ((r < 13.1) | ((v <= 4.1) & (r <= 20.0)) | (c & (v <= 4.1) & (r <= 33.8))
        | (((v <= 6.0) & (r <= 25.0)) & ~te.is_new_merchant.astype(bool)))

preds = predicate_masks(tr, te)
labels = [p[0] for p in preds]
T = np.stack([p[1] for p in preds])
S = np.stack([p[2] for p in preds])
te_u = np.zeros(len(te), bool)
for i, j in itertools.combinations_with_replacement(range(len(labels)), 2):
    mm = T[i] if i == j else (T[i] & T[j])
    if mm.sum() < 750 or (mm & yb).any():
        continue
    tm = S[i] if i == j else (S[i] & S[j])
    if (tm & ~zte).sum() < 100:
        continue
    te_u |= tm
cells = te_u & ~zte

s = base.copy()
s[pure | cells] -= 2.0
out = U(s)
assert out[pure | cells].max() < out[~(pure | cells)].min()
assert np.isfinite(out).all() and len(out) == 299984
pd.DataFrame({'id': ids, 'is_fraud': out}).to_csv(OUT, index=False, lineterminator='\n')
print(f'm={M}: pure {int(pure.sum()):,} cells {int(cells.sum()):,} -> {OUT.name}')
