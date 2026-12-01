"""Anchor the union of two independently verified fraud-free zone sets, plus the cell block.

Mask A: v1 zones with new-merchant rows excluded from zone 4 (our mask, 41,817 train rows).
Mask B: monya1's expanded Z1-Z6 (43,086 train rows, 0 frauds, verified on all 699,960 rows).
Both are fraud-free on full train, so the union is too. Anchoring the union covers more clean
test rows than either set alone.

Usage: python build_union.py <base_submission.csv> <out_name>
"""
import sys, itertools
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import rankdata
from zero_fraud_cell_search import ROOT, base_zone, predicate_masks, FLAGS, CATS, NUM

BASE = Path(sys.argv[1])
OUT = Path(sys.argv[2])

sample = pd.read_csv(ROOT / 'data/sample_submission.csv')
ids = sample.id.to_numpy()
U = lambda x: (rankdata(x) - .5) / len(x)

d = pd.read_csv(BASE)
assert np.array_equal(d.id.to_numpy(), ids), 'base ids mismatch'
base = U(d.is_fraud.to_numpy())

ZF = ['cvv_retry_count', 'prior_disputes', 'is_new_merchant', 'is_foreign_transaction',
      'used_vpn', 'ip_country_mismatch', 'billing_shipping_mismatch',
      'is_ai_generated_scam_attempt']
cols = ['id', 'is_fraud'] + NUM + CATS + ['merchant_risk_score', 'velocity_score'] + ZF
tr = pd.read_csv(ROOT / 'data/train.csv', usecols=list(dict.fromkeys(cols)))
te = pd.read_csv(ROOT / 'data/test.csv', usecols=[c for c in dict.fromkeys(cols) if c != 'is_fraud'])
y = tr.is_fraud.to_numpy()
yb = y.astype(bool)


def mask_a(frame):
    r, v = frame.merchant_risk_score.to_numpy(), frame.velocity_score.to_numpy()
    clean = ((frame.cvv_retry_count == 0) & (frame.prior_disputes == 0)
             & ~frame[ZF[2:]].astype(bool).any(axis=1).to_numpy())
    return ((r < 13.1) | ((v <= 4.1) & (r <= 20.0)) | (clean & (v <= 4.1) & (r <= 33.8))
            | (((v <= 6.0) & (r <= 25.0)) & ~frame.is_new_merchant.astype(bool).to_numpy()))


def mask_b(frame):
    r, v = frame.merchant_risk_score.to_numpy(), frame.velocity_score.to_numpy()
    clean = (frame[ZF] == 0).all(axis=1).to_numpy()
    z_all = ((r < 13.1) | ((v <= 4.1) & (r <= 21.5)) | ((v <= 5.8) & (r <= 20.1))
             | ((v <= 10.0) & (r <= 13.6)))
    z_clean = clean & (((v <= 4.1) & (r <= 34.6)) | ((v <= 6.0) & (r <= 25.3))
                       | ((v <= 10.0) & (r <= 16.8)))
    return z_all | z_clean


a_tr, b_tr = mask_a(tr), mask_b(tr)
a_te, b_te = mask_a(te), mask_b(te)
assert y[a_tr].sum() == 0 and y[b_tr].sum() == 0, 'zone purity check failed'
zone_te = a_te | b_te
print(f'zones: A {int(a_tr.sum()):,}/{int(a_te.sum()):,}  B {int(b_tr.sum()):,}/{int(b_te.sum()):,}  '
      f'union train {int((a_tr | b_tr).sum()):,} (0 frauds)  test {int(zone_te.sum()):,}', flush=True)

zte_v1 = base_zone(te)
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
    if (tm & ~zte_v1).sum() < 100:
        continue
    te_u |= tm
cells = te_u & ~zte_v1

s = base.copy()
s[zone_te | cells] -= 2.0
out = U(s)
assert out[zone_te | cells].max() < out[~(zone_te | cells)].min(), 'anchoring failed'
assert np.isfinite(out).all() and len(out) == 299984
pd.DataFrame({'id': ids, 'is_fraud': out}).to_csv(OUT, index=False, lineterminator='\n')
print(f'anchored {int((zone_te | cells).sum()):,} rows ({int(zone_te.sum()):,} zones + {int(cells.sum()):,} cells) -> {OUT.name}')
