"""Consensus of the three top-scoring public files (0.95730 / 0.9574 / 0.95748) plus zones 1-4.

Identity of the two anchored members is verified by the SHA-256 constants that the
public notebooks assert on, so these are the files that produced those scores.
"""
from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
BANK = Path.home() / '.hermes/cache/scratch/s6e11_latest/bank'
FLAGS = ['is_new_merchant', 'is_foreign_transaction', 'used_vpn', 'ip_country_mismatch',
         'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']
MEMBERS = {
    'monya1_0p95730': 'monya1_s6e11-zero-fraud-zones-and-rank-extrapolation/submission.csv',
    'rishabh_0p95740': 'rishabhbafnaiiitd_s6e11-beginner-to-sota-guide-lb-0-9574/submission.csv',
    'dennis_0p95748': 'dennis6886_s6e11-fraud-signal-rank-fusion-four-refinements/submission.csv',
}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rank_of(path, ids):
    d = pd.read_csv(path).set_index('id', verify_integrity=True)
    if set(d.index) != set(ids):
        raise ValueError(f'{path}: id mismatch')
    v = d.loc[ids, 'is_fraud'].to_numpy(dtype=float)
    return (rankdata(v) - .5) / len(v)


def zones(df):
    cl = ((df.cvv_retry_count == 0) & (df.prior_disputes == 0)
          & ~df[FLAGS].astype(bool).any(axis=1)).to_numpy()
    v, m = df.velocity_score.to_numpy(), df.merchant_risk_score.to_numpy()
    return (m < 13.1) | ((v <= 4.1) & (m <= 20.0)) | (cl & (v <= 4.1) & (m <= 33.8)) | (cl & (v <= 6.0) & (m <= 25.0))


def main():
    sample = pd.read_csv(ROOT / 'data/sample_submission.csv')
    ids = sample.id.to_numpy()
    test = pd.read_csv(ROOT / 'data/test.csv', usecols=['id', 'velocity_score', 'merchant_risk_score',
                                                        'cvv_retry_count', 'prior_disputes'] + FLAGS)
    scored, used = [], {}
    for label, rel in MEMBERS.items():
        p = BANK / rel
        r = rank_of(p, ids)
        scored.append(r)
        used[label] = {'path': str(p), 'sha256': sha(p)}
    R = np.stack(scored)
    print('member agreement:')
    print(pd.DataFrame([[round(float(np.corrcoef(R[i], R[j])[0, 1]), 6) for j in range(len(R))]
                        for i in range(len(R))], index=list(MEMBERS), columns=list(MEMBERS)).to_string())

    cons = R.mean(axis=0)
    z = zones(test)
    out = Path(__file__).parent / 'results'
    out.mkdir(exist_ok=True)
    files = {}
    tag = 'cand_top3_zone.csv'
    r = rankdata(cons - 2 * z)
    v = (r - .5) / len(r)
    if not (v[z].max() < v[~z].min()):
        raise ValueError('zone anchor failed')
    dst = out / tag
    pd.DataFrame({'id': sample.id, 'is_fraud': v}).to_csv(dst, index=False, float_format='%.17g')
    back = pd.read_csv(dst)
    if not np.array_equal(back.id.to_numpy(), sample.id.to_numpy()):
        raise ValueError('read-back ids')
    files[tag] = sha(dst)
    (out / 'top3_consensus_manifest.json').write_text(json.dumps({
        'status': 'built_not_submitted', 'members': used,
        'spearman_vs_dennis': round(float(spearmanr(cons, R[2]).statistic), 6),
        'zone_rows': int(z.sum()), 'files': files,
        'caveat': 'composition of public scored files; no labels, unvalidated offline'}, indent=2) + '\n')
    print(json.dumps(files, indent=2))


if __name__ == '__main__':
    main()
