# 03 — Verified zero-fraud mask

The only mechanism in the whole campaign that added a repeatable gain to **any** base ordering.

| | |
|---|---:|
| Gain | **+0.00020 on three different bases** |
| Bases | 0.95779→0.95799, 0.95797→0.95817, 0.95799→0.95819 |
| Zones | 19,241 test rows / 44,972 train rows / **0 frauds** |
| Cells | 63 cells / 15,203 test rows |
| Union parked | 33,598 rows |
| Optimal support floor | **750** training rows per cell |

## The mechanic

Find regions of feature space containing **zero** frauds across 700k labelled rows, then park their
test rows strictly below every other row:

```python
s = rank01(base)
s[mask] -= 2.0
out = rank01(s)
assert out[mask].max() < out[~mask].min()
assert y[train_mask].sum() == 0
```

A parked row is a guaranteed-correct ordering against every positive above it. At a 1.6699% base
rate, a 750-row cell with zero frauds has p ≈ 3.7e-6 by chance — structural, not noise.

## The support curve

| support | cells | test rows | public |
|---:|---:|---:|---:|
| 1500 | 26 | 12,641 | 0.95795 |
| 1000 | 53 | 14,640 | 0.95799 |
| **750** | **63** | **15,203** | **0.95800** |
| 500 | 66 | 15,302 | 0.95715 |
| 300 | 74 | 15,748 | 0.95716 |

The cliff between 750 and 500 is family-wise selection error: expected frauds are 12.5 at 750 but
8.4 at 500, and you search hundreds of cells. Adding 523 further verified rows changed the score by
**exactly 0** — the mechanic saturates.

## Rules used

```
Zone A: risk < 13.1
      | velocity <= 4.1 & risk <= 20.0
      | clean & velocity <= 4.1 & risk <= 33.8
      | velocity <= 6.0 & risk <= 25.0 & NOT is_new_merchant

Zone B: risk < 13.1 | v<=4.1 & r<=21.5 | v<=5.8 & r<=20.1 | v<=10.0 & r<=13.6
      | clean & (v<=4.1 & r<=34.6 | v<=6.0 & r<=25.3 | v<=10.0 & r<=16.8)

clean = cvv_retry_count == 0 & prior_disputes == 0 & no flags
```

**The `NOT is_new_merchant` clause matters.** The published four-zone union is *not* fraud-pure:
43,577 train rows containing **6 frauds**, all in Zone 4, all `is_new_merchant=True`. Excluding them
purified the rule and swung the anchor by **+0.00035**.

## Cells

Vocabulary: quantiles 0.02/0.05/0.10/0.20/0.50 on all 13 numeric columns, categorical values above
support, and **both polarities of every flag** (omitting the complements finds zero cells — the pure
regions live exactly there). Keep a pair only if `train_rows >= 750`, `train_frauds == 0`, and
`new_test_rows_outside_zones >= 100`.

Enumeration is bit-packed (`np.packbits` + `np.bitwise_count`); the unpacked version takes ~115
billion element-ops and never finishes.

## Files

- `zero_fraud_cell_search.py` — the search, with the manifest writer.
- `build_cells.py` / `build_union.py` — build the mask and apply it to a base.
- `build_mask_ablation.py` — the cells-only / zones-only / both decomposition (cells-only 0.95818,
  both 0.95819 → the zone anchor is worth +1e-5).

## Caveat

This is a **public-split** gain. It adds correctly to any base, but the base itself is inflated by
0.0065 relative to its own members, and none of that survives a private board unchanged.
