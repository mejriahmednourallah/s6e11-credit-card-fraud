# 01 — Honest mixture-of-experts + RealMLP

**This is the branch that generalizes.** It is a real model with a real CV, and it is what a private
leaderboard would reward.

| | |
|---|---:|
| OOF (mean fold AUC) | **0.9518208009185416** |
| Public LB | **0.95197** |
| Submission | `submission_moe_realmlp10.csv`, sha256 `aae3ebe0de36f1281e43675ea012e3d32fd8e4880dfd044ab1c9f8bef5cb73ff` |

## Recipe

```
final = 0.9 · rank(MoE) + 0.1 · rank(RealMLP)

MoE   = 0.9 · rank(0.55 · bank + 0.45 · tree) + 0.1 · Σ softmax(router)·experts
experts = [anchor, cnn_pure, gen_tree_blend, tabpfn_100k, tabpack]
router features = amount (log, scaled), sin/cos(hour), one-hot channel,
                  clipped (tree − bank), |tree − bank|, anchor
```

The router is a soft mixture with a **bounded 20% share**: 80% of the score stays fixed to the
anchor, so routing can only reorder inside a small band. That bound was deliberate and is why the
MoE did not blow up.

## Why it plateaued

Eight model families — GPT-2 target-first LMs, shallow LightGBM with digit/target encodings, spline
GLM, digit CNN, RealMLP, TabPack, TabPFN, GEN — span essentially **one dimension**: λ₁/n = 0.961,
mean pairwise Spearman 0.956. Adding members moved the score by <1e-4.

An error-driven routing experiment (`error_moe`) fitted a bounded per-row gate over the seven
experts with uniform vs near-margin pair mining, six pytest acceptance gates, and L-BFGS. Result:
hard_gate 0.9518281721761289 vs hard_fixed 0.9518295247750332 — **+7.37e-6 against its own matched
control**. No submission. The gate learned nothing the fixed weights did not already have.

## Files

- `moe.py` — the five-expert soft mixture, router fit, AUC helpers.
- `build_submission.py` — builds test predictions from aligned OOF/test artifacts.
- `../train_baseline.py` (on `main`) — a standalone 5-fold LightGBM that needs nothing but the CSVs.

## Running it

`moe.py` expects the OOF bank produced earlier in the campaign (`pairwise_rank_audit.loader` and
saved `fold*.npz` prediction artifacts). Those artifacts are **not** shipped here — they are several
hundred MB of third-party predictions. `train_baseline.py` on `main` is the runnable entry point;
`moe.py` is the record of what was actually fitted.

## Honest assessment

This branch scored 0.0065 below the chained submissions on the public board and would very likely
have beaten them on the private 80%. If you are choosing one approach from this repo to trust on
unseen data, choose this one.
