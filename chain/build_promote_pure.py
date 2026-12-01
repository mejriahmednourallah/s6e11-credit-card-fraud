"""Promote test rows that sit in high-purity fraud cells but are ranked mid-risk by the chain.

The earlier promote attempt used model flags (weak evidence) and lost 4e-5. This uses training
cells with >=0.80 observed fraud rate and >=100 support (strong evidence), and only touches rows
the chain places below the 0.90 percentile. Asymmetric: a handful of rows, large gain if they are
frauds, negligible cost if not.

Usage: python build_promote_pure.py <min_rate> <min_support> <below_pct> <out_name>
"""
import sys
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import rankdata

MIN_RATE = float(sys.argv[1])
MIN_SUP = int(sys.argv[2])
BELOW = float(sys.argv[3])
OUT = Path(sys.argv[4])

ROOT = Path('/home/ahmednour/kaggle-fraud-research')
HOME = Path.home() / '.hermes/cache/scratch'
tr = pd.read_csv(ROOT / 'data/train.csv')
te = pd.read_csv(ROOT / 'data/test.csv')
ids = pd.read_csv(ROOT / 'data/sample_submission.csv').id.to_numpy()
U = lambda x: (rankdata(x) - .5) / len(x)
y = tr.is_fraud.to_numpy()

base = U(pd.read_csv(ROOT / 'research/goodpjw_realmlp/results/v32_union_cells750.csv')
         .set_index('id').loc[ids, 'is_fraud'].to_numpy())
chain = U(pd.read_csv(HOME / 'a32/submission.csv').set_index('id').loc[ids, 'is_fraud'].to_numpy())

preds = {}


def add(name, trm, tem):
    preds[name] = (np.asarray(trm, bool), np.asarray(tem, bool))


for c, qs in (('merchant_risk_score', (80, 90, 95)), ('velocity_score', (80, 90, 95))):
    for q in qs:
        v = np.percentile(tr[c], q)
        add(f'{c}>{q}', tr[c] > v, te[c] > v)
        add(f'{c}<={q}', tr[c] <= v, te[c] <= v)
for c in ('cvv_retry_count', 'prior_disputes'):
    for v in (1, 2, 3):
        add(f'{c}>={v}', tr[c] >= v, te[c] >= v)
for c in ('is_new_merchant', 'is_foreign_transaction', 'used_vpn', 'ip_country_mismatch',
          'billing_shipping_mismatch', 'is_ai_generated_scam_attempt'):
    add(c, tr[c].astype(bool), te[c].astype(bool))
for c in ('merchant_category', 'card_type', 'auth_method', 'channel', 'device_type'):
    for v in tr[c].unique():
        add(f'{c}={v}', tr[c] == v, te[c] == v)

names = list(preds)
hot = np.zeros(len(te), bool)
cells_used = 0
for k in (1, 2, 3):
    for combo in itertools.combinations(names, k):
        m = np.ones(len(tr), bool)
        s = np.ones(len(te), bool)
        for n in combo:
            m &= preds[n][0]
            s &= preds[n][1]
        ns = int(m.sum())
        if ns < MIN_SUP:
            continue
        vm_rate = float(y[m].mean())
        if vm_rate < MIN_RATE:
            continue
        hot |= s
        cells_used += 1

promote = hot & (chain < BELOW)
print(f'cells used {cells_used}  hot test rows {int(hot.sum()):,}  '
      f'of those ranked below {BELOW}: {int(promote.sum()):,}', flush=True)
if promote.sum() == 0:
    raise SystemExit('nothing to promote')

s = base.copy()
s[promote] = 0.9995
out = U(s)
assert np.isfinite(out).all() and len(out) == 299984
pd.DataFrame({'id': ids, 'is_fraud': out}).to_csv(OUT, index=False, lineterminator='\n')
print(f'promoted {int(promote.sum()):,} -> {OUT.name}')
