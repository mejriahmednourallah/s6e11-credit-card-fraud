# 02 — Public CSV consensus bank

Rank-averaging the public submission ecosystem.

| | |
|---|---:|
| Public LB | **0.95348** |
| Submission ref | 58996378 |
| Inputs | 309 CSVs from 60 public notebooks |
| After dedup | 231 members → **59 lineages** (largest lineage 39) |
| Weighting | inverse-cluster weights at `CLUSTER_RHO = 0.999` |
| Runtime | 528 s |

## What this taught

The ecosystem is **one ordering wearing many costumes**. After hash-verifying the public outputs,
ρ(monya1, dennis) = 1.000000 and ρ(rishabh, ·) = 0.99996. Deduplicating 231 files down to 59
lineages and weighting by inverse cluster size still produced only 0.95348 — below the single best
public file. Averaging correlated orderings cannot beat the best member.

It was, however, the step that proved the field was chain-based rather than model-based, which is
worth more than the 0.0015 it added.

## Files

- `build_bank_consensus.py` — the 231-member dedup + inverse-cluster rank average.
- `build_top3_consensus.py` — the smaller top-3 variant.

## Running it

Point `BANK_DIR` at a directory of public `submission*.csv` files. The scripts align by `id`,
rank-transform each file, cluster at the given ρ threshold, and average within clusters.
