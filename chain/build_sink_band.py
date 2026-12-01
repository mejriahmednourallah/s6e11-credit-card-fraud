"""Sink verified-clean rows that the chain ranks in the profitable band.

Out-of-fold measurement: held-out rows inside sub-750 clean cells have a fraud rate of 0.04% /
0.25% / 0.90% in chain bands p0-0.5 / p0.5-0.7 / p0.7-0.9, all below the 1.67% break-even implied
by the AUC pair weights — but 11.2% at p0.9+, which is why sinking the whole set (the support-500
experiment, 0.95715) failed.

So this sinks only rows below p0.9. Cells require zero positives on both halves of train.

Usage: python build_sink_band.py <hi_band> <out_name>
"""
import sys
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import rankdata

HI = float(sys.argv[1])
OUT = Path(sys.argv[2])

ROOT = Path('/home/ahmednour/kaggle-fraud-research')
HOME = Path.home() / '.hermes/cache/scratch'
tr = pd.read_csv(ROOT / 'data/train.csv')
te = pd.read_csv(ROOT / 'data/test.csv')
ids = pd.read_csv(ROOT / 'data/sample_submission.csv').id.to_numpy()
U = lambda x: (rankdata(x) - .5) / len(x)
y = tr.is_fraud.to_numpy().astype(bool)
chain = U(pd.read_csv(HOME / 'a32/submission.csv').set_index('id').loc[ids, 'is_fraud'].to_numpy())
base = U(pd.read_csv(ROOT / 'research/goodpjw_realmlp/results/v32_union_cells750.csv')
         .set_index('id').loc[ids, 'is_fraud'].to_numpy())

preds = {}


def add(name, trm, tem):
    preds[name] = (np.asarray(trm, bool), np.asarray(tem, bool))


for c in ('merchant_risk_score', 'velocity_score', 'amount_usd', 'distance_from_home_km',
          'hours_since_last_txn', 'account_balance_usd'):
    for q in (25, 50, 75, 90):
        v = np.percentile(tr[c], q)
        add(f'{c}q{q}a', tr[c] > v, te[c] > v)
        add(f'{c}q{q}b', tr[c] <= v, te[c] <= v)
for c in ('cvv_retry_count', 'prior_disputes', 'txn_count_last_24h'):
    for v in (1, 2):
        add(f'{c}>={v}', tr[c] >= v, te[c] >= v)
for c in ('is_new_merchant', 'is_foreign_transaction', 'used_vpn', 'ip_country_mismatch',
          'billing_shipping_mismatch', 'is_ai_generated_scam_attempt'):
    add(c, tr[c].astype(bool), te[c].astype(bool))
for c in ('merchant_category', 'card_type', 'auth_method', 'channel', 'device_type'):
    for v in tr[c].unique():
        add(f'{c}={v}', tr[c] == v, te[c] == v)

names = list(preds)
PTR = np.packbits(np.stack([preds[n][0] for n in names]), axis=1)
PTE = np.packbits(np.stack([preds[n][1] for n in names]), axis=1)
PY = np.packbits(y)
rng = np.random.default_rng(0)
half = rng.random(len(tr)) < 0.5
PA = np.packbits(y & half)
PB = np.packbits(y & ~half)
NTE = len(te)
print(f'predicates {len(names)}', flush=True)

clean = np.zeros(PTE.shape[1], np.uint8)
n = 0
for k in (1, 2, 3):
    for combo in itertools.combinations(range(len(names)), k):
        m = PTR[combo[0]].copy()
        for i in combo[1:]:
            m &= PTR[i]
        sup = int(np.bitwise_count(m).sum())
        if sup < 100 or sup >= 750:
            continue
        if int(np.bitwise_count(m & PY).sum()):
            continue
        if int(np.bitwise_count(m & PA).sum()) or int(np.bitwise_count(m & PB).sum()):
            continue
        t = PTE[combo[0]].copy()
        for i in combo[1:]:
            t &= PTE[i]
        clean |= t
        n += 1

cleanb = np.unpackbits(clean)[:NTE].astype(bool)
sink = cleanb & (chain < HI)
print(f'clean cells {n:,}  rows {int(cleanb.sum()):,}  sinking below p{HI}: {int(sink.sum()):,}', flush=True)
if sink.sum() == 0:
    raise SystemExit('nothing to sink')

s = base.copy()
s[sink] -= 1.0
out = U(s)
assert np.isfinite(out).all() and len(out) == NTE
pd.DataFrame({'id': ids, 'is_fraud': out}).to_csv(OUT, index=False, lineterminator='\n')
print(f'sank {int(sink.sum()):,} -> {OUT.name}')
