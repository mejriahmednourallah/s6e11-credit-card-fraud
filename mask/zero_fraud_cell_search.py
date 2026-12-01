"""Search for deterministic zero-fraud cells beyond the four published zones.

Only cells with at least MIN_SUPPORT training rows and exactly zero frauds are kept;
at a 1.67% base rate a 1,500-row cell has an expected 25 frauds, so a chance zero is
astronomically unlikely and no multiple-testing correction is needed at this size.
Cells are dropped when they add no test rows outside the existing zone block,
because those rows are already anchored and cannot gain anything.
"""
from pathlib import Path
import itertools
import json
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FLAGS = ['is_new_merchant', 'is_foreign_transaction', 'used_vpn', 'ip_country_mismatch',
         'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
CATS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
NUM = ['amount_usd', 'hours_since_last_txn', 'txn_count_last_24h', 'distance_from_home_km',
       'card_age_months', 'customer_age', 'account_balance_usd', 'cvv_retry_count',
       'velocity_score', 'time_of_day_hour', 'day_of_week', 'merchant_risk_score', 'prior_disputes']
MIN_SUPPORT = 1500
MIN_NEW_TEST = 200


def base_zone(df):
    cl = ((df.cvv_retry_count == 0) & (df.prior_disputes == 0)
          & ~df[FLAGS].astype(bool).any(axis=1)).to_numpy()
    v, m = df.velocity_score.to_numpy(), df.merchant_risk_score.to_numpy()
    return (m < 13.1) | ((v <= 4.1) & (m <= 20.0)) | (cl & (v <= 4.1) & (m <= 33.8)) | (cl & (v <= 6.0) & (m <= 25.0))


def predicate_masks(train, test):
    """Thresholds from train, applied to both frames; returns [(label, train_mask, test_mask)]."""
    out = []
    for c in NUM:
        vt, vs = train[c].to_numpy(), test[c].to_numpy()
        for q in (0.02, 0.05, 0.10, 0.20, 0.50):
            t = float(np.quantile(vt, q))
            out.append((f'{c}<={t:.6g}', vt <= t, vs <= t))
            if q in (0.02, 0.10):
                out.append((f'{c}>{t:.6g}', vt > t, vs > t))
    for c in CATS:
        st, ss = train[c].astype(str).to_numpy(), test[c].astype(str).to_numpy()
        vals, counts = np.unique(st, return_counts=True)
        for val in vals[counts >= MIN_SUPPORT]:
            out.append((f'{c}=={val}', st == val, ss == val))
    for c in FLAGS:
        bt, bs = train[c].astype(bool).to_numpy(), test[c].astype(bool).to_numpy()
        out.append((f'not {c}', ~bt, ~bs))
        out.append((f'{c}', bt, bs))
    return out


def main():
    cols = ['id', 'is_fraud'] + NUM + CATS + FLAGS
    train = pd.read_csv(ROOT / 'data/train.csv', usecols=cols)
    test = pd.read_csv(ROOT / 'data/test.csv', usecols=[c for c in cols if c != 'is_fraud'])
    y = train.is_fraud.to_numpy()
    ztr, zte = base_zone(train), base_zone(test)
    print(f'base zones: train {int(ztr.sum())} (frauds {int(y[ztr].sum())}), test {int(zte.sum())}')

    preds = predicate_masks(train, test)
    labels = [p[0] for p in preds]
    T = np.stack([p[1] for p in preds])
    S = np.stack([p[2] for p in preds])
    print(f'predicates {len(labels)}')

    rows = []
    for i, j in itertools.combinations_with_replacement(range(len(labels)), 2):
        mask = T[i] if i == j else (T[i] & T[j])
        n = int(mask.sum())
        if n < MIN_SUPPORT or y[mask].any():
            continue
        tmask = S[i] if i == j else (S[i] & S[j])
        new = int((tmask & ~zte).sum())
        if new < MIN_NEW_TEST:
            continue
        rows.append({'rule': labels[i] if i == j else f'{labels[i]} & {labels[j]}',
                     'train_rows': n, 'train_frauds': int(y[mask].sum()),
                     'test_rows': int(tmask.sum()), 'test_rows_outside_zone': new})
    df = pd.DataFrame(rows).sort_values('test_rows_outside_zone', ascending=False)
    print(f'zero-fraud cells kept: {len(df)}')
    print(df.head(30).to_string(index=False))
    out = Path(__file__).resolve().parent / 'results/zero_fraud_cell_search.csv'
    df.to_csv(out, index=False)
    (out.parent / 'zero_fraud_cell_manifest.json').write_text(json.dumps({
        'min_support': MIN_SUPPORT, 'min_new_test': MIN_NEW_TEST, 'predicates': len(labels),
        'base_zone_test_rows': int(zte.sum()), 'cells_kept': int(len(df)),
        'file': str(out)}, indent=2) + '\n')


if __name__ == '__main__':
    main()
