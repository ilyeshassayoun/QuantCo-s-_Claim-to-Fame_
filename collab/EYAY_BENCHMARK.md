# Beating eyay — benchmark, diagnosis and validated change

**Snapshot:** 22 August 2026, 18:35 UTC, after game 27.
**Standing:** eyay **+95,630** (1st of 17). Harissa Eagles **-30,323** (8th of 17).

---

## 0. Data corrections made first

Two defects had to be fixed before any comparison meant anything.

1. **`simulate.fetch` silently truncated long games.** It requested
   `page_size=1000` without following pagination; game 8 has 1,248 rows per team,
   so real settled transactions were dropped and the reconstructed score
   disagreed with the official leaderboard. Fixed, and every cached game refetched.
2. **Scores were being approximated instead of read.** A round's official score
   is exactly recoverable from settled rows: an issuer receives `amount`; a
   reviewer pays `amount` if it accepted and `1.5 * amount` if it rejected a
   charge that was nevertheless fair. This now reproduces all 24 official cells
   to **0.00**.

The counterfactual engine was then validated by replaying each team's own
reconstructed submission: it matches the official score on **39 of 40**
team-games. The single miss (eyay, game 22) is a capped charge, which is itself
evidence for the cap law below.

## 1. The rule the field had not written down

`cap = max(2000, 4 * t)`

* Nine teams settled at **exactly 2000.00** on game 22 line 1, whose threshold is
  under 246 — 4t cannot explain that, so there is an absolute floor at 2000.
* Four teams settled at **exactly 3848.48** on game 19 line 4, whose threshold
  bracket is (854, 1242]; 3848.48 / 4 = 962.12 sits inside it.
* No receipt anywhere in 24 games exceeds `max(2000, 4 * t_hi)`. Zero violations.

Two consequences follow directly:

* Because `cap >= 4t > t`, **any charge above the cap is necessarily fraudulent**,
  so rejecting it is always free.
* **A rejected fraudulent charge costs the issuer nothing.** None of the 78,608
  settled transactions is negative. Over-charging has no penalty — only the
  opportunity cost of forfeiting the guaranteed payment a fair charge earns.

## 2. eyay versus Harissa Eagles

| Metric | eyay | Harissa Eagles |
|---|---:|---:|
| Cumulative | **+95,630** | -30,323 |
| Issuer income | **642,635** | 542,593 |
| Reviewer cost | 547,005 | 572,917 |
| Median round | +1,549 | -180 |
| Worst round | -13,065 | **-22,555** |
| Positive / negative rounds | 15 / 8 | 10 / 12 |
| Total excluding best round | +59,754 | -47,492 |
| Share of lines charged at zero | **23%** | 35% |
| Median charge / threshold | **0.88** | 0.52 |

**79% of the 126k gap is issuer income; only 21% is reviewer cost.**

### The whole field says the same thing

| | correlation with net score |
|---|---:|
| Issuer income | **+0.984** |
| Reviewer cost | -0.310 |
| Share of lines charged at zero | **-0.838** |

Issuer income spreads **650,961** across the 17 teams; reviewer cost spreads only
**131,240**. Every team's reviewer cost lands between 1.45x and 1.79x the
unavoidable floor — including `makalu`, who charged nothing all competition,
scored -584,400, and still had the third-*best* cost ratio. **Reviewer play
barely moves the ranking. Issuing does.**

## 3. Where our points actually went

Measured against perfect knowledge (charge exactly `t`, accept exactly `t`):

| Cause | Points | Events | Per event |
|---|---:|---:|---:|
| Under-estimated — charge left money on the table | 324,321 | 120 | 2,703 |
| **Zero charge on a line with a positive threshold** | **243,633** | 95 | 2,565 |
| Over-estimated — charge above the threshold | 112,106 | 44 | 2,548 |
| Wrongly rejected a fair charge (0.5a penalty) | 107,034 | 741 | 144 |
| Accepted a fraudulent charge | 102,204 | 271 | 377 |

Largest single lines: game 10 line 3 (stolen watch, charged 4,500 against
t = 7,225, -43,600); game 20 line 1 (upgraded AC unit zeroed, t = 2,345,
-37,520); game 12 line 12 (painting restoration zeroed, t = 2,321, -37,144);
game 17 line 16 (large-area drying, charged 549 against t = 2,666, -33,870).

**Of the 70 lines we have ever priced at zero, 65 had a positive threshold.**

## 4. Candidates tested — and mostly rejected

Everything below was scored with rolling-origin validation: for round N the
policy sees only rounds completed before N.

| Candidate | Rolling-origin result | Verdict |
|---|---:|---|
| **Floor charge of 50 on zero lines** | **+11,600 over 15 rounds** | **adopt** |
| Acceptance limit 0.50x estimate | -23,057 | reject |
| Absolute exposure ceiling (~800) | +25k in sample, but +40,787 of it is game 24 alone | reject |
| Category calibration, partial pooling | -16,696 | reject |
| Size-banded charge multipliers | -57,759 | reject |
| Log-log estimate calibration | worse out-of-sample error (0.657 vs 0.478) | reject |
| Charge fraction 0.80 / 0.85 | -2,610 / -2,749 income | reject |
| Confidence-conditioned pricing | corr(confidence, error) only -0.118 | not actionable |

**The frozen 0.90 / 1.00 pair is confirmed, not merely tolerated.**

* Issuer income peaks at 0.85–0.90 in *every* threshold-bracket scenario and
  falls off a cliff at 1.00.
* The acceptance limit is right for a reason that is now derivable rather than
  fitted: accepting a charge is worth it exactly when
  `0.5a * P(t >= a) > min(a, cap) * P(t < a)`, i.e. when **P(fair) > 2/3**.
  Measured on 2,227 real accept/reject decisions, charges up to 1.00x our
  estimate are fair 67–78% of the time and charges at 1.00–1.25x are fair 61%.
  The break-even sits almost exactly at our current limit.

The in-sample optima that looked attractive (limit 0.40, ceiling 800) collapse
under leave-one-out: excluding game 24 alone, dropping the limit to 0.50 *loses*
13,803.

## 5. The change that was deployed

```python
MIN_CHARGE = 50.0   # excluded / unrelated / missing lines charge this, limit stays 0
```

A zero charge is **strictly dominated**. It forfeits income and buys no
protection, because our reviewer cost depends only on our acceptance limit, never
on our charge. If the floor charge is above the threshold it is rejected at no
cost; if it is below, all 16 reviewers pay it.

| | Baseline 0.90/1.00 | + floor charge 50 |
|---|---:|---:|
| Total (23 rounds) | 95,143 | **110,793** |
| Median round | 3,285 | **4,593** |
| Worst round | -28,524 | **-27,724** |
| Negative rounds | 8 | **7** |
| Total excluding best round | 24,848 | **40,248** |
| Bootstrap 5–95% of total | -26,374 .. 233,149 | **-12,516 .. 252,148** |

* Improves **15 of 23** rounds and worsens **none** — it cannot, by construction.
* Positive in all five threshold/opponent-bracket scenarios (+9,400 to +18,650).
* Every floor from 10 to 250 improves the total, so the level is not a knife edge.
  50 maximises the median round and the count of rounds improved.
* The acceptance limit on those lines stays at **0**: their median threshold is
  only 12, so raising it just buys other teams' fraud (-3,878).

Game 27, submitted before the change went live, priced 3 of its 4 lines at zero.

## 6. Ranked lessons from eyay

1. **Charge on nearly every line.** This is the single strongest predictor of
   rank in the whole field (-0.838). eyay zeroes 23% of lines; we zero 35%; every
   team below -140k zeroes more than half.
2. **Charge close to the threshold, not far under it.** eyay's median charge is
   0.88x the threshold against our 0.52x. Under-charging is our largest single
   loss category.
3. **Never let a whole line go to zero because part of it is excluded.** Price the
   like-for-like baseline and drop only the upgrade excess.
4. **Reviewer discipline is a tie-breaker, not the game.** eyay accepts only 19%
   of charges, but the entire field's reviewer cost fits in a narrow band.
5. **Aggression is asymmetric and free.** A rejected charge costs an issuer
   nothing; only the reviewer is ever penalised.

## 7. What is still open

* **Estimate quality is the binding constraint**, and every mechanical correction
  tried here failed out of sample. Improvement has to come from the estimator
  itself, not from arithmetic applied afterwards.
* Opponent limits are only *lower*-bounded when nobody charged above them, so the
  replay systematically under-rewards charges more aggressive than the field's.
  The floor-charge gain is therefore a conservative figure.
* `artifacts/` is overwritten by any re-analysis. `ledger/` now holds an
  append-only copy; re-analysis of a completed game must restore from it.

## 8. Availability: the game 28 incident

Game 28 was lost outright. Two watchers were running at once, both decrypted the
case into the same directory and called the model together, and 24s of pre-model
latency left only a 30s budget. The call timed out and nothing was submitted.

Measured over the 23 replayable rounds, a missed round costs an average of
**28,126 points of forfeited issuer income**. On the reviewer side a missing
submission behaves exactly like rejecting everything, which is within **271
points** of our normal limit rule -- so the wrongful-rejection exposure is real
but second-order. Game 28 itself settled at exactly 0 because no charge in that
round was fair.

Two fixes, both live:

- **One watcher only.** A second one races on `cases/case_NN` and doubles the
  model load at the worst possible moment.
- **An insurance submission.** As soon as the invoice line numbers are parsed,
  the runner submits `MIN_CHARGE / 0` on every line -- no model call, so it lands
  about a second after the game opens, and any later stage replaces it. It is
  never worse than submitting nothing (identical zero limits, charges that can
  only earn) and is worth **+7,380 per round on average, positive in 23 of 23
  rounds**. On game 29 it landed at 0.8s and the preliminary replaced it at 16.5s.

## 9. Recommendation for the next live game

Run **0.90 charge / 1.00 limit / 50 floor charge / insurance first**, on a single
watcher. That is what is deployed. Change nothing else. Do not react to a single
round: on this evidence a round's result is dominated by threshold luck, and
every parameter that looked worth tuning failed chronological validation.

**Rollback** is two independent switches: `MIN_CHARGE = 0.0` restores the previous
pricing exactly, and deleting the insurance block in `run_game` restores the
previous submission flow. Neither touches the model prompt, the schema, or the
0.90/1.00 pair.

## Reproducing

```bash
PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -q   # 31 tests
```

`field_analysis.py` reconstructs settled rounds, `counterfactual.py` scores a
policy against the real field, `evaluate.py` runs rolling-origin validation,
`estimates.py` loads our per-line estimates, `invoice_lines.py` and
`categories.py` supply line text and coarse category tags.
