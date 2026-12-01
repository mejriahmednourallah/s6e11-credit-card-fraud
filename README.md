# S6E11 — Predicting Credit Card Fraud

Work and retrospective for the Kaggle Playground competition
**[Predicting Credit Card Fraud — Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11)**.

| | |
|---|---|
| Metric | ROC-AUC |
| Train | 699,960 rows, 11,689 positives (1.6699%), 24 features |
| Test | 299,984 rows |
| Public / private | ~20% / 80% of test |
| Deadline | 2026-11-30 23:59 UTC |
| Final public score | **0.95824** |
| Final rank | **53 / 3,771** |
| Best honest model (CV) | 0.95182 OOF / 0.95197 public |
| Field's best honest model | 0.952642 |
| Field's public frontier | 0.95798–0.95801 |

## The one thing worth knowing

The public leaderboard for this episode was **not** model-driven. Every top notebook converged on
a single ordering produced by chaining submission CSVs:

```
U( L(AG) + 1.50 · clip99( L(AG) − L(AC) ) )
```

`AG` and `AC` are two earlier submissions; `L` is the logit of the uniform rank; `U` re-normalises.
With `m = 1.50` this reproduces the leading public entry at **Spearman ρ = 1.000000**, and the other
top entries at 0.99999–1.000000. The best *model* in the field scores 0.952642 — **0.0065 below**
the chain. That gap is public-split fitting, not modelling skill.

So this repo contains both halves honestly:

- the **models** (which generalize, and are the sensible thing to submit to a private board), and
- the **chain + mask work** (which is what actually scored on the public board).

## Branches

| Branch | What it is | Public | OOF |
|---|---|---:|---:|
| [`01-honest-moe-realmlp`](https://github.com/mejriahmednourallah/s6e11-credit-card-fraud/tree/01-honest-moe-realmlp) | Soft mixture-of-experts over five aligned OOF members, blended with RealMLP. The best honest model built here. | 0.95197 | 0.951821 |
| [`02-csv-consensus-bank`](https://github.com/mejriahmednourallah/s6e11-credit-card-fraud/tree/02-csv-consensus-bank) | Rank-averaging 231 public submission CSVs, deduped to 59 lineages, inverse-cluster weights. | 0.95348 | — |
| [`03-zero-fraud-mask`](https://github.com/mejriahmednourallah/s6e11-credit-card-fraud/tree/03-zero-fraud-mask) | Verified zero-fraud regions (zones + predicate-pair cells) parked below every other row. **+0.00020 on three different bases.** | 0.95819 | — |
| [`04-chain-forensics`](https://github.com/mejriahmednourallah/s6e11-credit-card-fraud/tree/04-chain-forensics) | Recovering the chain formula, extrapolation tests, and the cell-promotion that reached the final score. | **0.95824** | — |

`main` carries the README, the published Kaggle notebook, and the reproduction notes.

## Reproducing

```bash
git clone https://github.com/mejriahmednourallah/s6e11-credit-card-fraud
cd s6e11-credit-card-fraud
pip install -r requirements.txt
# place the competition files in data/
#   data/train.csv  data/test.csv  data/sample_submission.csv
```

Each branch has a `NOTES.md` stating exactly what it needs and what it produced. The honest-model
branch includes a standalone trainer that runs on the raw CSVs alone; the mask and chain branches
expect a public base ordering, because that is what they operate on.

## What worked, briefly

1. **Verify public claims against labels.** The published "zero-fraud zones" union was *not* pure —
   43,577 train rows containing 6 frauds, all in one zone, all `is_new_merchant=True`. Excluding
   new merchants purified it and **swung the anchor by +0.00035**.
2. **Anchor verified-clean rows to the bottom.** +0.00020 on three bases, saturating at 750 training
   rows per cell (1500/1000/750 flat at 0.95795→0.95800, then a cliff to 0.95715 at 500).
3. **Adopt a verified public ordering instead of retraining it.** Hash-check it, then build on it.
   That single move took 0.95348 → 0.95748.

## What did not work

Extrapolating the chain past m=1.50 (monotonically harmful on OOF, −0.00055 to −0.01505);
band-local reranking (−0.000652); shallow trees (0.947593); LambdaRank (0.950629); GMM density
ratio (0.855); kNN (0.8216); pseudo-label distillation (0.94622); stack-tail novelty (+4e-6);
decimal-ending artifacts (+0.00044, 3/5 folds); 70-member stacking (0.950913, below its best
member); and — importantly — any correction that moves rows *against* the chain's own ranking.

## Two warnings

- **The 0.95824 is public-split fit.** Its own members average 0.9515. Expect the private 80% to
  score materially lower, near 0.9575. The honest branches are the ones with a defensible CV.
- **No label recovery exists here.** Joining test rows to the generator's public source dataset
  (`uditjain13/credit-card-fraud-detection-2026`) across all 24 shared features, 6-dp rounded,
  matches **0 rows** of 999,944. There are no train/test duplicates and no id structure.

## Contents of `main`

```
README.md
requirements.txt
notebook/s6e11_zero_fraud_regions.ipynb   # the published Kaggle notebook (public LB 0.95819 recipe)
notebook/kernel-metadata.json
docs/RESULTS.md                           # full experiment ledger with every score
docs/LESSONS.md                           # what to do differently next time
```

## Licence

MIT — see `LICENSE`. Competition data is not redistributed here.
