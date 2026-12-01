# Lessons

Written after the deadline, from the experiment ledger rather than from memory.

## 1. Establish whether the leaderboard is model-driven before training anything

Pull the top public output CSVs and compute Spearman ρ between them.

- ρ ≈ 1 → the board is a chain; models cannot reach it. Here the top cluster sat at
  ρ = 0.99999–1.000000 and reproduced one formula at `m = 1.50`.
- The best honest model in the entire field scored 0.952642, which is **0.0065 below** the chain.
  A week of modelling could not have closed that gap, because the gap was not modelling.

## 2. Verify public claims against labels

The published "zero-fraud zones" were a claim. Recomputed: 43,577 train rows containing **6
frauds**, all in Zone 4, all `is_new_merchant=True`. Excluding new merchants purified the rule and
swung the anchor by **+0.00035** — the single largest true gain of the session, found in minutes.

## 3. Validate on the quantity you will change

The worst submission (−0.00200) came from an out-of-fold table computed with a **0.9515 model's**
percentiles, applied to **chain** percentiles. The measurement was right; the proxy was wrong.

**Rule:** a candidate that reorders chain-ranked rows is *unsubmittable* unless validated on
chain-ranked rows — which training labels cannot supply. Do not spend a slot to find out.

## 4. Parameter sweeps belong in compute, not in submissions

- Support floor: 1500/1000/750 flat, then 500 → −0.00085. Take the knee; never sweep on the board.
- Purity: ≥80% gave +5e-5, ≥70% gave −0.00024. Break-even is the 1.67% base rate; compute it first.

## 5. Blending a weaker model into a stronger base loses

0.28 weight on a 0.9528 model cost 7e-5 on a 0.95824 base. It works for the other team because
their anchor is 0.95782 and the donor dilutes their errors. Check which side is stronger first.

## 6. A null result can be the strongest evidence

Reordering the 33,598 parked rows by model risk changed the score by **exactly zero** — possible
only if the block contains no frauds. That is worth more than the +0.00005 it was compared with,
provided you state it as a bound (< 5e-5 invisible) rather than a proof.

## 7. Know the deadline in the competition's time zone

Deadline 23:59 **UTC**; the daily submission cap resets at 00:00 UTC — **one minute after** the
deadline. Burning slots early is therefore unrecoverable. Read the rules page for
"up to two (2) Final Submissions" *before* planning the last hour.

## 8. Publishing is its own engineering task

A notebook that ran locally still failed three times on Kaggle's runner: data mounts at
`/kaggle/input/competitions/<slug>/`, kernel sources at `/kaggle/input/notebooks/<user>/`, and a
title change **renames the slug and drops the sources**. One pinned source kernel was deleted
mid-session. Assert expected counts inside the notebook; never trust a path.

## 9. What the public score is worth

0.95824 public, produced by 59 submissions and a chain. The honest branches in this repo have
lower public scores and better CV. The private 80% will decide which was right, and it will not
be kind to public-split fit.
