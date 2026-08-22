# Harissa Eagles — Strategy and Performance Report

> **Superseded snapshot:** This report preserves the game-16 analysis for audit
> history. The current game-28 score, diagnosis, algorithms, and implementation
> roadmap are in `collab/STRATEGY_ALGORITHM_ROADMAP.md`.

**Snapshot:** 22 August 2026, immediately after game 16  
**Team:** Harissa Eagles  
**Official standing:** 6th of 17 teams, **+6,467.28 points**

## Executive summary

The automated system has materially improved performance. Games 1–6 produced
**-19,777.39**, while games 7–16, the period covered by the automated runner,
produced **+26,244.67**. Every game from 7 through 16 received a submission, and
the mean observed submission time was approximately 22.1 seconds inside a
60-second window. Operational reliability is therefore a real strength.

The score is nevertheless fragile. We are only **5,213.13 points ahead of 7th**,
**36,070.49 behind 5th**, and **67,861.63 behind the leader**. Five consecutive
positive games from 7–11 added +40,466.57, but games 12–16 then gave back
14,221.90. The current rank reflects a small positive balance between +47,171.70
of winning rounds and -40,704.41 of losing rounds.

The main weakness is not case ingestion or submission availability; it is the
translation from case evidence to a line-specific hidden threshold. Across 108
bounded line observations with a positive model estimate, the ratio of the
inferred threshold to the estimate ranges from **0.14 at the 10th percentile to
2.14 at the 90th percentile**. A global multiplier cannot correct an error band
that wide.

The current **0.90 charge / 1.00 acceptance-limit** rule is a defensible frozen
baseline for maximizing the existing in-sample replay total. It should not yet
be presented as proven out of sample. On games 7–15 it replays to approximately
+68.0k, versus the official +26.2k actually scored, but about +70.3k of that
replay comes from game 10 alone; remove each strategy's best game and the
0.90/1.00 replay is slightly negative. The apparent uplift is therefore
high-variance and sensitive to the threshold reconstruction method.

The next improvement should be uncertainty-aware, category-conditioned pricing,
supported by a clean decision ledger and rolling holdout evaluation. The
two-stage submission design is directionally correct as an availability measure,
but a refined result should overwrite the preliminary result only after a
quality gate—not merely because the second model call completed.

## 1. Current strategy

### 1.1 Case processing

For each scheduled game, the runner:

1. Polls the game schedule and retrieves the decryption key.
2. Decrypts the case archive and extracts the description, policy, invoices, and
   visual evidence.
3. Extracts text from text files and PDFs, and attempts to recover every printed
   invoice position number.
4. Sends the case to `gpt-5-mini` with a strict JSON schema and low reasoning
   effort.
5. Requires one decision per line: coverage, relatedness, best and conservative
   gross fair value, confidence, charge, and acceptance limit.
6. Sets excluded or unrelated items to 0/0 and submits covered items.

The live logic skips images when an invoice has more than 25 lines because the
39-line case took about 57 seconds with images and 32–33 seconds without them.
The API timeout is 50 seconds and retries are disabled to preserve the fixed
submission window.

### 1.2 Pricing rule

For every covered and related line, the current code computes:

```text
reference estimate = max(best estimate, conservative estimate)
charge             = 0.90 × reference estimate
acceptance limit   = 1.00 × reference estimate
```

This replaced a rapid sequence of global rules visible in the code history:
model-selected prices, then approximately 0.75/0.45, 0.60/0.40, 0.80/0.40,
0.80/0.80, 0.80/1.00, and finally 0.90/1.00. That sequence demonstrates useful
learning, but also the cost of reacting to individual rounds.

There is an internal inconsistency to remove: the prompt asks for a charge based
on 75–88% of the *conservative* estimate, while the code overwrites it with 90%
of the maximum of the two estimates. Because the conservative value is normally
lower, `max(best, conservative)` effectively discards it. The model also emits
charge and limit fields that the program ignores.

### 1.3 Post-round learning

The repository contains three useful analytical layers:

- Transaction reconstruction to infer team charges, acceptance limits, and
  brackets for the hidden threshold.
- A grid backtest over global charge and limit fractions.
- Threshold-to-estimate ratio and simple size-segment analyses.

These tools have already refuted three tempting changes: round-specific
retuning, a blunt large-versus-small estimate split, and medium reasoning effort
without other changes. This is valuable negative evidence.

### 1.4 Two-stage submission work in progress

The working tree contains an uncommitted two-stage design:

- Submit a text-only, low-effort preliminary result first.
- Attempt an image-assisted, medium-effort refinement only when enough time
  remains.
- Keep the preliminary submission if refinement fails or finishes too late.

Keeping the preliminary result is the correct default. A successful first
submission is much more valuable than no submission. The current refinement
policy still needs a quality gate because completion alone does not demonstrate
that the new estimate is better. In game 16, the preliminary and refined results
were identical.

## 2. Official scorecard

The following values come from the live leaderboard matrix and are exact as of
the snapshot time.

| Game | Case theme | Round score | Cumulative score |
|---:|---|---:|---:|
| 1 | Pool-house water damage and upgrades | -8,273.70 | -8,273.70 |
| 2 | Surge-damaged electronics | -5,143.89 | -13,417.59 |
| 3 | No scored activity | 0.00 | -13,417.59 |
| 4 | Home-entertainment surge claim | +330.06 | -13,087.53 |
| 5 | Kitchen water damage and upgraded table | -13,064.92 | -26,152.45 |
| 6 | Simple electronics surge claim | +6,375.07 | -19,777.39 |
| 7 | Fixed air-conditioning surge claim | +11,773.81 | -8,003.58 |
| 8 | Multi-floor townhouse water damage | +5,893.22 | -2,110.35 |
| 9 | Tree impact on garden shed | +1,606.22 | -504.13 |
| 10 | Overseas robbery of a watch | +17,168.50 | +16,664.37 |
| 11 | Small cellar leak | +4,024.81 | +20,689.18 |
| 12 | Washing-machine leak and art restoration | -6,547.75 | +14,141.43 |
| 13 | Heating-pipe repair plus unrelated work | -1,052.29 | +13,089.14 |
| 14 | Bicycle recovery and locksmith | -359.73 | +12,729.41 |
| 15 | Cellar leak with a long, inconsistent invoice set | -6,262.13 | +6,467.28 |
| 16 | Theft from a private car | 0.00 | +6,467.28 |

### Score summary

| Metric | Result |
|---|---:|
| Official total | +6,467.28 |
| Rank | 6 / 17 |
| Positive / negative / zero games | 7 / 7 / 2 |
| Best game | Game 10, +17,168.50 |
| Worst game | Game 5, -13,064.92 |
| Mean per scheduled game | +404.21 |
| Standard deviation per game | 7,633.07 |
| Games 1–6 | -19,777.39 |
| Games 7–16 | +26,244.67 |
| Games 7–11 | +40,466.57 |
| Games 12–16 | -14,221.90 |
| Gap to 5th | 36,070.49 |
| Lead over 7th | 5,213.13 |
| Gap to leader | 67,861.63 |

### Operational performance

Live submission durations for games 7–16 were approximately 19.4, 33.4, 23.1,
14.8, 21.6, 17.9, 26.5, 14.7, 40.2, and 9.5 seconds.

- Submission availability: **10/10 games** from game 7 onward.
- Mean duration: **22.1 seconds**.
- Median duration: approximately **20.5 seconds**.
- Slowest successful submission: **40.2 seconds** on the 29-line game 15.
- Minimum observed headroom: approximately **19.8 seconds**, before allowing
  for polling and clock differences.

This supports preserving the reliable preliminary path and treating refinement
as optional.

## 3. What the backtests actually show

### 3.1 Global multiplier grid

Fourteen games are replayable from the current cache (games 1, 2, and 4–15),
covering 206 line indices on which at least one team charged a positive amount.
Thresholds are bracketed from transactions and represented by bracket midpoints,
so the figures below are estimates rather than official counterfactual scores.

| Charge / limit | Replay total | Worst game | Negative games |
|---|---:|---:|---:|
| **0.90 / 1.00** | **+97,123** | -12,330 | 5 |
| 0.90 / 1.20 | +95,861 | -14,519 | 5 |
| 0.80 / 1.00 | +92,210 | -10,539 | 4 |
| 0.90 / 0.80 | +91,760 | -10,249 | 4 |
| 0.80 / 0.80 | +86,847 | -8,930 | 5 |

The 0.90/1.00 pair maximizes the raw in-sample total in the tested grid. The
0.80/1.00 rule sacrifices about 4.9k of replay total while improving the worst
round by about 1.8k and reducing the loss count by one. Because the competition
scores cumulative points and we are far behind the leader, the higher-expected-
value 0.90/1.00 rule is reasonable as a frozen baseline. It is not a validated
general rule.

### 3.2 Correction to the current status headline

The status note says 0.90/1.00 would have produced about +72.9k over games 7–15,
versus +32.5k actually delivered. Those periods are one game out of date:

- **Games 7–14:** replay ≈ +72.9k; official actual = +32.5k.
- **Games 7–15:** replay ≈ +68.0k; official actual = +26.2k.

The current estimated opportunity gap is therefore about **+41.8k** for games
7–15, not about +40.4k on the periods stated in the status file.

That opportunity estimate needs a major qualification: the 0.90/1.00 replay on
games 7–15 receives approximately **+70.3k from game 10**. Excluding each pair's
single best game leaves the 0.90/1.00 total at roughly **-2.2k**. The selected
rule has the best replay total and median among the tested candidates, but the
headline total is dominated by one jackpot round.

### 3.3 Estimate calibration

With game 15 included, 108 line items have both a positive estimate and a finite
threshold bracket. Their inferred `threshold / estimate` distribution is:

| Percentile | Ratio |
|---:|---:|
| 10th | 0.14 |
| 25th | 0.29 |
| 50th | 0.72 |
| 75th | 1.32 |
| 90th | 2.14 |

The empirical issuer-revenue proxy `fraction × P(threshold ≥ charge)` peaks at a
0.90 charge fraction in the tested range. Only about 43% of bounded lines have a
threshold at least 90% of the model estimate, but the higher amount compensates
for the lower hit rate in aggregate.

Large estimates remain systematically high: for estimates of at least 500, the
median ratio is about **0.42**, versus **0.85** below 500. A blunt size-dependent
rule nevertheless reduced the replay total materially, so size is a useful
feature but not a sufficient pricing policy. Category, evidence quality, and
coverage uncertainty need to be modeled jointly.

### 3.4 Coverage classification

Of 136 cached line items whose transaction data proves a positive lower bound on
the hidden threshold, the model assigned a zero estimate to only two—about
**1.5% false exclusions on confirmed-positive lines**. This is strong recall,
but the two misses are informative:

- Game 11, line 9: a 50 m² room-drying item.
- Game 15, line 9: six hours of insulation removal and disposal, with a confirmed
  threshold lower bound near 498.

The second miss also illustrates cross-document inconsistency. Game 15's case
description describes a small cellar leak, while the invoices include roof-space,
kitchen, and furniture work. The model needs an explicit evidence-conflict state
instead of making a high-confidence binary choice from inconsistent inputs.

## 4. Limitations and data-quality risks

1. **Thresholds are not known exactly.** Replays use the midpoint between public
   lower and upper bounds. The reconstructed score differs materially from the
   official score on some games, especially game 9. Counterfactual results should
   be reported as intervals or sensitivity bands.

2. **The analysis is in sample.** The multiplier grid is selected and evaluated
   on the same small set of games. There is no rolling holdout or leave-one-game-
   out report.

3. **The sample is selected.** The ratio analysis excludes unbounded thresholds,
   zero estimates, and lines on which no positive charge is recoverable. Its 108
   observations are not a random sample of all invoice lines.

4. **Artifacts do not preserve the live decision.** Re-running a completed game
   can overwrite `game_XX_analysis.json`, so the file may no longer represent the
   payload submitted during the live window. This prevents exact strategy
   attribution by game.

5. **The backtest ranking code contradicts its comment.** The code says it ranks
   candidates by each game's share of its best score, but it actually sorts by
   raw total. The displayed “% of best” can also become nonsensical when a game's
   best tested outcome is negative.

6. **Confidence is collected but unused.** Pricing does not change with model
   confidence or the gap between best and conservative estimates.

7. **The image budget is poorly allocated.** `visual_context` processes files in
   name order. A multi-page invoice PDF can consume all four image slots before
   damage photos are added, even though the invoice text has already been
   extracted.

8. **Index extraction is permissive.** Every standalone one-to-three-digit number
   in a PDF is treated as a possible invoice index. Quantities or page elements
   can become false indices. Exact-set validation can then reject an otherwise
   usable preliminary payload.

9. **The case path is not portable.** `cases/` is a symlink to a Desktop folder.
   A watcher started elsewhere or moved to another machine can fail before model
   analysis begins.

10. **A running watcher does not load later code edits.** Deployment should record
    the exact Git revision and require an intentional restart after a tested
    change.

## 5. Prioritized improvements

### P0 — protect the next live submissions

#### 1. Freeze the pricing rule

Keep 0.90/1.00 unchanged until a predeclared rolling evaluation demonstrates a
better alternative. Do not change it in response to a single game's score.
Version the rule in configuration and write that version into every submission
artifact.

#### 2. Preserve the preliminary payload

Always keep the preliminary submission if refinement fails, times out, returns
an invalid payload, or fails a quality check. This directly answers the open
question in `CLAUDE_STATUS.md`: **there is no objection; preserving it is the
correct failure policy.**

For the preliminary path, a model omission should be filled with a conservative
0/0 line and submitted with a warning. Refusing the entire payload because one
line is absent converts a local loss into a full-game failure. Strict validation
should remain for a refinement that would overwrite an existing result.

#### 3. Add a refinement quality gate

Do not overwrite merely because the second call completed. Require:

- exact line coverage and valid finite values;
- no unexplained covered/excluded flips;
- bounded estimate movement, unless tied to visual evidence;
- a minimum remaining submission reserve;
- an explicit reason for every changed line.

Until a holdout replay shows benefit from medium effort, use refinement mainly
for image-sensitive or low-confidence lines.

#### 4. Prioritize photos over invoice renders

Send damage photos first. Use extracted PDF text for invoices and render invoice
pages only when text extraction fails. This should improve visual evidence while
reducing latency and token load.

#### 5. Make deployment observable

Log and persist the Git revision, model, prompt version, pricing-rule version,
game start age, per-stage latency, and exact submitted payload. Restart the live
watcher intentionally after deploying the two-stage code.

### P1 — improve the decision model

#### 6. Replace point estimates with distributions

For each line, request and retain:

- normalized category;
- best estimate;
- defensible low and high values;
- probability of a zero threshold;
- confidence in coverage and causality separately;
- evidence supporting the estimate;
- evidence conflicts.

The charge should maximize expected issuer revenue under this distribution. The
acceptance decision should separately minimize expected reviewer cost for the
opponent charges likely to be encountered. These are different optimization
problems and should not share a global multiplier by default.

#### 7. Build hierarchical category priors

No reliable per-category prior currently exists in the repository. It can be
built from the cached cases, but the sample is too small for many independent
categories. Start with broad groups:

- labor;
- commodity materials;
- drying and leak detection;
- transport, disposal, call-out, and fees;
- electronics and ordinary contents;
- high-value contents;
- excluded, duplicate, upgrade, or unrelated work.

Use a global prior with partial pooling into category and value bands. The
large-estimate median ratio of 0.42 is evidence for shrinkage, not for a hard
500-unit cutoff.

#### 8. Use confidence rather than merely recording it

Calibrate confidence against historical absolute error and zero-threshold errors.
Low-confidence lines should receive wider posterior distributions and more
conservative reviewer limits. Remove confidence from the schema if it cannot be
calibrated and acted upon.

#### 9. Handle evidence conflicts explicitly

Add a reconciliation step across the policy, narrative, invoice, and photos.
When sources disagree, the model should emit `evidence_conflict=true`, identify
the conflict, and avoid high-confidence exclusions. Games 11 and 15 show that a
single false exclusion can discard a material valid line.

### P1 — make the evaluation trustworthy

#### 10. Create an immutable decision ledger

For every model call and submission, append a timestamped record containing the
raw analysis, derived payload, model metadata, pricing version, latency, and
official final score. Never overwrite the live artifact with a post-round
analysis. This will make per-game attribution reproducible.

#### 11. Validate chronologically

Use rolling-origin evaluation: select parameters on games available before round
N, then score them on N. Report total, median, worst game, loss frequency, and
performance with the single best game removed. Require a minimum improvement
across several holdout rounds before changing production.

#### 12. Represent threshold uncertainty

Compute a lower and upper counterfactual score across each threshold bracket,
not only a midpoint. A strategy improvement should survive reasonable choices
inside those brackets. The official actual score should be ingested directly
from the leaderboard rather than approximated by the simulator.

#### 13. Fix the backtest objective and reporting

Choose and name the objective explicitly:

- raw expected total for leaderboard maximization;
- robust total excluding the largest round;
- downside-controlled total;
- or an agreed weighted combination.

Then sort by that objective and remove the invalid “% of best” calculation for
negative-best games.

### P2 — harden operations

#### 14. Make invoice parsing structural

Parse the POS/description/quantity/unit table rather than collecting every
standalone integer. Normalize the final payload to the parsed invoice line set.

#### 15. Make case storage configurable

Support `CASES_DIR` with an explicit startup check for the archive count and
writeability of the extraction directory. Avoid relying on the current Desktop
symlink.

#### 16. Add deterministic tests

Use mocked model responses and submission APIs to test missing lines, duplicates,
negative and non-finite prices, late starts, stage-one timeout, refinement
timeout, stale schedules, and submission confirmation mismatches.

## 6. Recommended execution plan

### Before the next round

1. Keep 0.90/1.00 frozen.
2. Ensure the preliminary payload always remains valid and submitted.
3. Require a quality gate before refinement overwrites it.
4. Prioritize actual photos and stop rendering invoices by default.
5. Restart the watcher on the intended code revision and verify that revision in
   the log.

### Over the next three completed rounds

1. Start the immutable submission ledger.
2. Fix backtest sorting and add score intervals.
3. Tag historical lines into the broad categories above.
4. Run rolling-origin comparisons of the fixed baseline against a shrinkage-based
   category model.
5. Do not promote the new model unless it improves multiple holdout rounds and is
   not dependent on one jackpot.

### Success criteria

- 100% timely preliminary-submission rate.
- No whole-game loss caused by a single omitted line.
- Exact submitted payload and code version recoverable for every game.
- Photo evidence included whenever present and relevant.
- Counterfactual reports show threshold ranges and official-score reconciliation.
- A proposed pricing change wins on rolling holdouts, median score, and a
  best-game-excluded robustness check before deployment.

## 7. Bottom line

The team has already solved the operational half of the problem: reliable,
automated, schema-constrained submissions are producing a positive post-game-6
record. The competitive gap now comes from decision calibration. The current
global 0.90/1.00 rule is the best available frozen baseline, but the evidence is
not strong enough to keep tuning global fractions.

The highest-value move is to preserve every live decision immutably, turn each
line estimate into a calibrated distribution conditioned on category and
evidence quality, and evaluate changes only on chronological holdouts. Combined
with a preliminary-first submission and a gated refinement, this offers the best
path to higher expected score without giving up the reliability already achieved.

## Sources used

- Live QuantCo leaderboard matrix after game 16.
- `collab/CLAUDE_STATUS.md`.
- `claim_runner.py`, including the uncommitted two-stage changes.
- `backtest.py`, `simulate.py`, `calibrate.py`, `ratio.py`, and `sizetest.py`.
- Cached field and estimate data for games 1, 2, and 4–15.
- Saved analyses and runner logs for games 1–16.
- Extracted case descriptions and invoice text for the completed games.
