# 04 — Chain forensics and cell promotion

How the final 0.95824 was reached, and what it cost.

| | |
|---|---:|
| Best public | **0.95824** (ref 59139512, re-filed 59142430) |
| Rank | 53 / 3,771 |
| Base | V32 chain, 0.95799 |
| Increment over base | +0.00025 |

## The chain

Every top public entry is one formula:

```
U( L(AG) + m · clip99( L(AG) − L(AC) ) )
```

`U` = uniform rank, `L` = logit of the uniform rank, `AG`/`AC` = two earlier donor submissions,
`clip99` = 0.5%/99.5% quantile clip. With `m = 1.50`, the reconstruction matches the leading public
entry at **Spearman ρ = 1.000000**; areebbb 0.999988, dennis 0.999990, mzishran V14 at m = 1.45
(ρ 0.999390).

**Extrapolating past m = 1.50 does not work.** Offline, on every OOF pair tested, it is monotonically
harmful: −0.00055 at m=0.5, −0.00189 at 1.0, −0.00402 at 1.5, −0.01505 at 3.0. The public board
showed 0.95785 at m=1.7.

## The promotion that produced the final score

20 test rows that sit inside **≥80%-pure fraud cells** but are ranked below p90 by the chain were
promoted to the top.

```
train purity >= 0.80, support >= 100  ->  41 cells, 913 test rows
of those, chain percentile < 0.90     ->  20 rows promoted
public: 0.95819 -> 0.95824            (+0.00005)
```

Break-even arithmetic: a negative at percentile q gains `q/n_neg` when sunk and a positive costs
`q/n_pos`; with `n_neg/n_pos = 59`, moving a row pays **iff its true fraud rate < 1.67%**.

That +0.00005 is **below the paired sd of 0.00005**. Treat it as noise that happened to land
positive, not as a demonstrated mechanism.

## What failed, and why it is in this branch

| Attempt | Result | Cause |
|---|---:|---|
| Promote at ≥70% purity (99 rows) | 0.95800 (−0.00024) | 70–80% band is above break-even |
| Sink 14,099 clean sub-750 rows ranked <p90 | **0.95623 (−0.00200)** | validated on a 0.9515 model's percentiles, applied to the chain's |
| Sink 6,736 clean sub-750 rows ranked <p30 | 0.95819 (0.0) | those rows were already inside the mask |
| Promote 26 rows (chain<0.5, model>0.9) | 0.95815 (−0.00004) | chain's low ranks are correct |
| Rescue 307 rows from the frozen block | 0.95818 (−0.00001) | block is clean |
| Reorder the masked block by model risk | 0.95819 (0.0) | **proves the block is fraud-free** |
| Tail fusion 0.72 rank + 0.28 prob | 0.95817 (−0.00007) | donor weaker than base |
| Band rerank (324,796 rows) | −0.000652 | base already encodes its best estimate |

The rule these produce: **when the chain and a purity cell disagree, the chain wins.** The one
exception is the 20-row promotion, and it is worth 5e-5 — inside noise.

## Files

- `build_promote_pure.py` — the ≥80%-purity promotion (the final score).
- `build_extrap.py` — chain extrapolation at m = 1.7 / 2.0.
- `build_sink_band.py` — the −0.002 failure, kept as the cautionary example.
- `build_tail_fusion.py` — the borrowed recipe that lost 7e-5 on a stronger base.
