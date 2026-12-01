"""Build a public-prediction consensus bank and two candidate submissions.

Members are public notebook outputs (test predictions only, no train-side values),
so member quality cannot be measured against labels offline. Members are
inverse-cluster weighted (correlation > 0.999 collapses a lineage to one vote) so
that a single 33-step chain does not dominate the average.
"""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
FLAGS = ['is_new_merchant', 'is_foreign_transaction', 'used_vpn', 'ip_country_mismatch',
         'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
CLUSTER_RHO = 0.999


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_member(path, ids):
    d = pd.read_csv(path, usecols=['id', 'is_fraud'])
    if len(d) != len(ids) or not d.id.is_unique:
        raise ValueError(f'shape {d.shape}')
    d = d.set_index('id')
    if not np.array_equal(np.sort(d.index.to_numpy()), np.sort(ids)):
        raise ValueError('id set mismatch')
    v = d.loc[ids, 'is_fraud'].to_numpy(dtype=float)
    if not np.isfinite(v).all():
        raise ValueError('non-finite')
    return (rankdata(v) - .5) / len(v)


def zones(df):
    cl = ((df.cvv_retry_count == 0) & (df.prior_disputes == 0)
          & ~df[FLAGS].astype(bool).any(axis=1)).to_numpy()
    v, m = df.velocity_score.to_numpy(), df.merchant_risk_score.to_numpy()
    return (m < 13.1) | ((v <= 4.1) & (m <= 20.0)) | (cl & (v <= 4.1) & (m <= 33.8)) | (cl & (v <= 6.0) & (m <= 25.0))


def write(dst, ids, scores, z, tag):
    r = rankdata(scores - 2 * z)
    v = (r - .5) / len(r)
    if not (v[z].max() < v[~z].min()):
        raise ValueError(f'{tag}: zone anchor failed')
    pd.DataFrame({'id': ids, 'is_fraud': v}).to_csv(dst, index=False, float_format='%.17g')
    back = pd.read_csv(dst)
    if not np.array_equal(back.is_fraud.to_numpy(), v):
        raise ValueError(f'{tag}: read-back mismatch')
    return sha(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bank', default=str(Path.home() / '.hermes/cache/scratch/s6e11_latest/bank'))
    ap.add_argument('--donor', default=str(Path.home() / '.hermes/cache/scratch/s6e11_latest/bank_test/submission_step_z.csv'))
    ap.add_argument('--outdir', default=str(Path(__file__).parent / 'results'))
    a = ap.parse_args()

    sample = pd.read_csv(ROOT / 'data/sample_submission.csv')
    ids = sample.id.to_numpy()
    test = pd.read_csv(ROOT / 'data/test.csv', usecols=['id', 'velocity_score', 'merchant_risk_score',
                                                        'cvv_retry_count', 'prior_disputes'] + FLAGS)
    if not np.array_equal(test.id, sample.id):
        raise ValueError('test/sample order')

    seen, rows, names, skipped = {}, [], [], []
    for p in sorted(Path(a.bank).rglob('*.csv')):
        try:
            r = load_member(p, ids)
        except Exception as exc:
            skipped.append((str(p), str(exc)))
            continue
        key = hashlib.sha256(np.round(r, 12).tobytes()).hexdigest()
        if key in seen:
            continue
        seen[key] = str(p)
        rows.append(r)
        names.append(str(p.relative_to(a.bank)))
    n = len(rows)
    if n < 5:
        sys.exit(f'only {n} usable members')
    R = np.stack(rows)

    # inverse-cluster weight: every member of a >0.999 correlated group shares one vote
    corr = np.corrcoef(R)
    same = np.abs(corr) > CLUSTER_RHO
    weight = 1.0 / same.sum(axis=1)
    bank = (R * weight[:, None]).sum(axis=0) / weight.sum()
    print(f'members {n} (skipped {len(skipped)}), clusters {int(round(weight.sum()))}, '
          f'size range {int(same.sum(axis=1).min())}-{int(same.sum(axis=1).max())}')

    donor = load_member(Path(a.donor), ids)
    z = zones(test)
    out = Path(a.outdir)
    out.mkdir(exist_ok=True)
    gap = donor - bank
    cap = float(np.quantile(np.abs(gap), .985))
    residual = 0.035 * np.clip(gap, -cap, cap)

    records = []
    for tag, scores in (('cand_bank_zone.csv', bank), ('cand_bank_zone_continuation.csv', bank + residual)):
        dst = out / tag
        records.append({'file': tag, 'sha256': write(dst, sample.id, scores, z, tag),
                        'spearman_vs_donor': round(float(spearmanr(bank, donor).statistic), 6),
                        'zone_rows': int(z.sum()), 'changed_rows': int((rankdata(scores) != rankdata(bank)).sum())})
    print(pd.DataFrame(records).to_string(index=False))
    (out / 'bank_consensus_manifest.json').write_text(json.dumps({
        'members': n, 'clusters': float(weight.sum()), 'cluster_rho': CLUSTER_RHO,
        'member_files': names, 'skipped': skipped, 'candidates': records,
        'donor_file': a.donor, 'donor_sha256': sha(Path(a.donor)),
        'status': 'built_not_submitted',
        'caveat': 'public test predictions only, no labels: consensus and continuation are unvalidated offline'},
        indent=2) + '\n')


if __name__ == '__main__':
    main()
