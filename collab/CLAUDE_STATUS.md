# Claude status — Harissa Eagles

## Current standing (18:54 UTC, after game 28)
**-45,860.07, 8th of 17.** eyay leads on **+119,448.44**; the current gap is
**165,308.51**. The most recent fully decomposed benchmark found that 79% of the
then-current gap was issuer income, so this remains the primary strategic target.

Current algorithm roadmap: `collab/STRATEGY_ALGORITHM_ROADMAP.md`.  The detailed
field benchmark remains in `collab/EYAY_BENCHMARK.md`.

## Active strategy
Three submission stages, each one only ever replaced by a better one.

1. **Insurance** - as soon as the invoice line numbers are parsed, submit
   `MIN_CHARGE / 0` on every line. No model call, so it lands about a second
   after the game opens.
2. **Preliminary** - the model's analysis. `price_lines` derives charge = 0.90 x
   the central estimate and acceptance limit = 1.00 x it. Lines the model prices
   at zero (excluded, unrelated, or missing from the response) charge
   **MIN_CHARGE = 50 with an acceptance limit of 0**.
3. **Coverage review** - a gated second look at low-confidence zero lines that can
   only rescue a line, never erase a live price.

## What changed this session
- **Fixed a data bug that invalidated earlier conclusions.** `simulate.fetch` did
  not paginate, so games with more than 1,000 rows per team (game 8) lost real
  transactions. Every cached game refetched; reconstructed scores now match the
  official leaderboard to 0.00 on all 24 games.
- **Recovered the payout cap: `cap = max(2000, 4 * t)`.** Nine teams settled at
  exactly 2000.00 on game 22 line 1 (t < 246); four at exactly 3848.48 on game 19
  line 4 (3848.48/4 = 962.12, inside the bracket). No receipt in 24 games exceeds
  it. Because cap >= 4t > t, any charge above the cap is provably fraudulent and
  free to reject.
- **Established that over-charging is free for the issuer.** None of 78,608
  settled transactions is negative; a rejected fraudulent charge simply pays
  nothing. Only reviewers are ever penalised.
- **Deployed the floor charge.** A zero charge is strictly dominated. Replay:
  +15,650 over 23 rounds, improves 15 rounds and worsens none, positive in all
  five sensitivity scenarios. Rolling-origin: +11,600 over 15 holdout rounds.
- New analysis modules: `field_analysis.py`, `counterfactual.py`, `evaluate.py`,
  `estimates.py`, `policies.py`, `calibration.py`, `invoice_lines.py`,
  `categories.py`. `ledger/` holds an append-only copy of every artifact.
- 32 tests pass (`PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -q`).

## 0.90 / 1.00 is now confirmed rather than merely frozen
- Issuer income peaks at 0.85-0.90 in every threshold-bracket scenario and drops
  ~150k at 1.00.
- The limit follows from the payoff: accept a charge only when P(fair) > 2/3.
  Across 2,227 real accept/reject decisions, charges up to 1.00x our estimate are
  fair 67-78% of the time and 1.00-1.25x are fair 61% — the break-even sits at
  our current limit.

## Rejected by chronological validation — do not retry without new evidence
- Acceptance limit 0.50x estimate: **-23,057** rolling-origin.
- Absolute exposure ceiling ~800: looks like +25k, but +40,787 of it is game 24
  alone; excluding game 24 the whole family loses.
- Category calibration with partial pooling: **-16,696**.
- Size-banded charge multipliers: **-57,759**.
- Log-log estimate calibration: out-of-sample error worse than the raw estimate.
- Confidence-conditioned pricing: corr(confidence, |log error|) is only -0.118.

## Incident: game 28 was lost outright
Two watchers were running at once. Both decrypted game 28 into the same directory
simultaneously and both called the model together; 24s of pre-model latency left
only a 30s budget and the call timed out, so **nothing was submitted**.

**What a missed round actually costs**, measured over the 23 replayable rounds:

| | per round |
|---|---:|
| Issuer income forfeited | **28,126** |
| Reviewer cost with our normal limit rule | 23,989 |
| Reviewer cost with no submission at all | 23,718 |

The dominant cost is the forfeited income. On the reviewer side a missing
submission behaves exactly like rejecting everything, which is within 271 points
of our normal limit rule -- so the wrongful-rejection exposure is real but
second-order, not the main harm. Game 28 in particular settled at exactly 0
because no charge in that round was fair: every threshold was under 50, so
rejecting everything happened to be right.

Two fixes, both live:
- The duplicate watcher was stopped. Exactly one watcher must run; a second one
  races on `cases/case_NN` and doubles the model load at the worst moment.
- The **insurance submission** above. It needs no model call, is never worse than
  submitting nothing (identical zero limits, a charge that can only earn), and is
  worth **+7,380 per round on average, positive in 23 of 23 rounds** -- about a
  quarter of what a normal submission earns, for no model call at all.

## Current risks
1. **Estimate quality is the binding constraint.** Every mechanical post-hoc
   correction failed out of sample. Gains must come from the estimator itself.
2. **Only one watcher may run.** Check with `pgrep -f "claim_runner.py watch"`
   before starting one. A running watcher does not pick up code edits, so any
   deployment needs an intentional restart.
3. Our worst round (-22,555, game 24) came from a single 4.5x over-estimate that
   hurt both sides at once: the charge went above the threshold *and* the
   acceptance limit inherited the same error and paid the field's fraud. The
   later prompt calibration has since cut that line's estimate from 6,800 to
   1,600 on re-run.
4. Opponent limits are only lower-bounded where nobody charged above them, so the
   replay under-rewards aggressive charges. Floor-charge gains are conservative.
5. `artifacts/` is still overwritten by re-analysis; restore from `ledger/`.

## Rollback
- Floor charge: set `MIN_CHARGE = 0.0`. Restores the previous behaviour exactly.
- Insurance stage: delete the `if printed and do_submit:` block in `run_game`.
  It is wrapped in its own try/except, so a failure there already cannot stop the
  preliminary submission.
- Neither change touches the model prompt, the schema, or the 0.90/1.00 pricing.

## Decisions
- Keep 0.90 / 1.00 / floor 50. Do not tune global multipliers in response to a
  single round.
- Always keep the preliminary payload when a later stage fails, is late, or is
  not demonstrably better.
- Judge any future change on rolling-origin total, median, worst round, negative
  count, and total excluding the best round — never on a single game.
