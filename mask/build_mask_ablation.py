"""Ablation on V32: zones only, cells only, both.

On V32 we have only ever measured the two mask components together (0.95819). On the older
base, zones contributed about +0.00001 and cells about +0.00015. If the zone anchor is dead
weight or harmful against V32's ordering, removing it is a free gain.

Usage: python build_mask_ablation.py <arm> <out_name>   arm = zones | cells | both
"""
import sys, itertools
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import rankdata
from zero_fraud_cell_search import ROOT, base_zone, predicate_masks, FLAGS, CATS, NUM

ARM = sys.argv[1]
OUT = Path(sys.argv[2])
HOME = Path.home() / '.hermes/cache/scratch'

sample = pd.read_csv(ROOT / 'data/sample_submission.csv')
ids = sample.id.to_numpy()
U = lambda x: (rankdata(x) - .5) / len(x)
base = U(pd.read_csv(HOME / 'a32/submission.csv').set_index('id').loc[ids, 'is_fraud'].to_numpy())

ZF = ['cvv_retry_count', 'prior_disputes', 'is_new_merchant', 'is_foreign_transaction',
      'used_vpn', 'ip_country_mismatch', 'billing_shipping_mismatch',
      'is_ai_generated_scam_attempt']
cols = ['id', 'is_fraud'] + NUM + CATS + ZF
tr = pd.read_csv(ROOT / 'data/train.csv', usecols=list(dict.fromkeys(cols)))
te = pd.read_csv(ROOT / 'data/test.csv', usecols=[c for c in dict.fromkeys(cols) if c != 'is_fraud'])
y = tr.is_fraud.to_numpy()
yb = y.astype(bool)


def mask_a(f):
    r, v = f.merchant_risk_score.to_numpy(), f.velocity_score.to_numpy()
    cl = ((f.cvv_retry_count == 0) & (f.prior_disputes == 0)
          & ~f[ZF[2:]].astype(bool).any(axis=1).to_numpy())
    return ((r < 13.1) | ((v <= 4.1) & (r <= 20.0)) | (cl & (v <= 4.1) & (r <= 33.8))
            | (((v <= 6.0) & (r <= 25.0)) & ~f.is_new_merchant.astype(bool).to_numpy()))


def mask_b(f):
    r, v = f.merchant_risk_score.to_numpy(), f.velocity_score.to_numpy()
    cl = (f[ZF] == 0).all(axis=1).to_numpy()
    za = ((r < 13.1) | ((v <= 4.1) & (r <= 21.5)) | ((v <= 5.8) & (r <= 20.1)) | ((v <= 10.0) & (r <= 13.6)))
    zc = cl & (((v <= 4.1) & (r <= 34.6)) | ((v <= 6.0) & (r <= 25.3)) | ((v <= 10.0) & (r <= 16.8)))
    return za | zc


assert y[mask_a(tr)].sum() == 0 and y[mask_b(tr)].sum() == 0
zone = (mask_a(te) | mask_b(te)) if ARM in ('zones', 'both') else np.zeros(len(te), bool)

zte1 = base_zone(te)
preds = predicate_masks(tr, te)
labels = [p[0] for p in preds]
T = np.stack([p[1] for p in preds])
S = np.stack([p[2] for p in preds])
tu = np.zeros(len(te), bool)
for i, j in itertools.combinations_with_replacement(range(len(labels)), 2):
    mm = T[i] if i == j else (T[i] & T[j])
    if mm.sum() < 750 or (mm & yb).any():
        continue
    tm = S[i] if i == j else (S[i] & S[j])
    if (tm & ~zte1).sum() < 100:
        continue
    tu |= tm
cells = (tu & ~zte1) if ARM in ('cells', 'both') else np.zeros(len(te), bool)

mask = zone | cells
if not mask.any():
    raise SystemExit('empty mask')
s = base.copy()
s[mask] -= 2.0
out = U(s)
assert out[mask].max() < out[~mask].min()
assert np.isfinite(out).all() and len(out) == 299984
pd.DataFrame({'id': ids, 'is_fraud': out}).to_csv(OUT, index=False, lineterminator='\n')
print(f'arm={ARM}: zones {int(zone.sum()):,} cells {int(cells.sum()):,} anchored {int(mask.sum()):,} -> {OUT.name}')
