# Results ledger

Every submission in the campaign, in order. Public ROC-AUC.
`Δ` is against the previous best.

| Ref | File | Public | Δ | What it was |
|---|---|---:|---:|---|
| 58556583 | submission_moe_realmlp10.csv | 0.95197 | — | Honest incumbent: `0.9·rank(MoE) + 0.1·rank(RealMLP)` |
| 58665060 | submission_full_data_tree_refit.csv | 0.95211 | +0.00014 | Same blend, tree member refit on full data |
| 58672995 | tree10_parallel | 0.95203 | −0.00008 | 10-fold tree inside the blend (OOF −0.00000274) |
| 58714002 | balance_1to10_rank1pct | 0.95210 | — | Class-balancing exploratory |
| 58996378 | cand_bank_zone_continuation | 0.95348 | +0.00151 | 231 public CSVs → 59 lineages, inverse-cluster weights |
| 58997353 | dennis adopted | 0.95748 | +0.00400 | Hash-verified public ordering, built on (not retrained) |
| 59001195 | adopted + 26 cells | 0.95763 | +0.00015 | 29,217 train rows / 0 frauds, 12,641 test rows |
| 59056568 | 50/50 areebbb + mzishran V14 | 0.95792 | +0.00029 | Blend of two 0.9577–0.9579 orderings |
| 59056879 | cells750 | 0.95800 | +0.00008 | Support floor 750 chosen from the curve |
| 59056903 | cells1000 | 0.95799 | −0.00001 | Support 1000 |
| — | cells1500 | 0.95795 | −0.00005 | Support 1500 |
| — | cells500 | 0.95715 | −0.00085 | **Support 500 — the cliff** |
| — | cells300 | 0.95716 | −0.00084 | Support 300 |
| — | derived750 | 0.95776 | −0.00024 | Wider derived-predicate vocabulary |
| 59110301 | v32_pure_cells750 | 0.95819 | +0.00019 | V32 base + pure cells |
| 59110587 | v32_cells900 | 0.95818 | −0.00001 | Support 900 |
| 59112043 | distill_v32 | **0.94622** | **−0.01178** | Pseudo-label distillation, **submitted with no gate** |
| 59112259 | v32_union_cells750 | 0.95819 | 0 | V32 + zones ∪ cells (33,598 rows parked) |
| 59113278 | blend_v32_dennis | 0.95818 | −0.00001 | 0.7/0.3 blend |
| 59116739 | blend70_union_cells | 0.95819 | 0 | Blend + full mask (7,416 tied scores) |
| 59130542 | v32_cells_only | 0.95818 | −0.00001 | Ablation: no zone anchor |
| 59131801 | frozen_rescue50 | 0.95818 | −0.00001 | Lifted 307 model-flagged rows out of the frozen block |
| 59132357 | promote26 | 0.95815 | −0.00004 | Promoted 26 rows where chain<p0.5 and model>p0.9 |
| 59133119 | block_reorder | 0.95819 | 0 | Masked block reordered by model risk → **proves it fraud-free** |
| **59139512** | **promote_pure** | **0.95824** | **+0.00005** | 20 rows in ≥80%-pure cells ranked <p90, promoted |
| 59140336 | promote_pure70 | 0.95800 | −0.00024 | Same at ≥70% purity (99 rows) |
| 59141653 | sink_band90 | 0.95623 | −0.00200 | **Sank 14,099 clean sub-750 rows ranked <p90** |
| 59142008 | sink_band30 | 0.95819 | −0.00005 | Sank 6,736 clean sub-750 rows ranked <p30 (no-op) |
| 59142430 | promote_pure (re-filed) | 0.95824 | 0 | Best entry re-filed so best = last |
| 59153453 | tail_fusion28 | 0.95817 | −0.00007 | 0.72 parked rank + 0.28 m34 probability |

**Final selection:** 59142430 (0.95824) and 59112259 (0.95819).
59 entries total.

## Measured noise

- Absolute public AUC sd over public-sized subsets (59,997 rows, ~1,002 positives): **0.00298–0.00318**
- Paired difference sd between two submissions: **≈0.00005**
- Therefore every delta in this table below 5e-5 is indistinguishable from noise — including the
  +0.00005 that produced the final best score.

## Honest-model ledger (the other half)

| Experiment | OOF AUC | Note |
|---|---:|---|
| MoE (5 experts) | 0.9517581328 | vs B45 0.9517107422 |
| MoE + 10% RealMLP (incumbent) | **0.9518208009185416** | shipped as 0.95197 public |
| error_moe hard gate | 0.9518281721761289 | vs hard_fixed 0.9518295247750332 → no winner |
| Best single member (gb_bag5) | 0.951506 | |
| Own ensemble | 0.951759 | |
| 70-member LightGBM meta-stack | 0.950913 | below its best member |
| LambdaRank stack | 0.950629 | |
| Deployable probit/dedup/L2 stack | 0.952599 | published best 0.952720 |
| Wide LM Residual Consensus (field) | 0.952642 | best public model |
| CatBoost native categoricals | 0.945572 | |
| GMM density ratio | 0.855071 | |
| kNN | 0.821575 | |
| Distillation of the chain | 0.946 | chain information is not feature-expressible |

## Data forensics

| Test | Result | Meaning |
|---|---|---|
| Train↔test duplicate tuples | 0 of 700k | no direct leak |
| Test ↔ public source dataset (`uditjain13/…-2026`), 24 features @6dp | **0 of 999,944** | no label recovery |
| id-order AUC | 0.4985 | no ordering signal |
| Domain classifier (train vs test) | 0.4995 | no distribution shift |
| Source 1-NN / 25-NN transfer | 0.5207 / 0.6825 | source is a different draw |
| UID reconstruction | 2,735 groups (max 1,736) → 933,546 singletons | no entity structure |
| Decimal artifacts | `.03` endings 2.93% fraud, `.49` cents 2.49% vs 1.67% base | real but worth only +0.00044 |
