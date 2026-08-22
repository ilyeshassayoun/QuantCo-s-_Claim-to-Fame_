# Claude status — Harissa Eagles

## Current commit
`eb587e8` (working tree carries uncommitted runner changes)

## Active strategy
Preliminary-first submission. Model returns per-line coverage plus a fair-value
estimate; `price_lines` derives charge = 0.90 x estimate and acceptance limit
= 1.00 x estimate. Excluded or unrelated lines go to 0/0. Refinement is now
opt-in and disabled pending evidence that it improves holdout scores.

## Important changes this session
- Environment built from scratch: venv, dependencies, `cases/` wired up.
- Watcher (`claim_runner.py watch --submit`) submits every round automatically.
- Invoice POS numbers parsed from the PDF and fed to the model; warns on omissions.
- API timeout 45s -> 50s; images skipped above 25 invoice lines (39-line case went
  57s -> 32s, inside the 60s window).
- Real photos now take priority over redundant invoice-page renders. Small cases
  include photos in the preliminary call; larger cases retain the text-only path.
- Invoice positions now use their PDF column coordinates. This fixed game 17's
  quantity `25 m²` being misread as a fictitious POS 25.
- Missing model lines are filled with 0/0, invented lines are dropped, and exact
  submitted payloads are preserved separately from repeatable analyses.
- Water-restoration, flooring, and painting estimates now use quantity-aware
  category priors learned from completed rounds. Global multipliers remain frozen.

## Tests and results
- `backtest.py` replays finished games against the real field.
- `calibrate.py` brackets hidden thresholds from rejection payouts (a rejection
  that still paid proves charge <= t). Verified sound: on game 9 line 1 a EUR 38
  charge was rejected unpaid, so t really is ~0 there.
- `ratio.py`: t/estimate over 86 lines — median 0.68, 10th pct 0.14, 90th pct 2.11.
  Expected take is FLAT across charge fractions 0.6-0.9.
- Refuted by measurement: size-dependent fractions, medium reasoning effort
  (identical coverage decisions, +9s latency), aggressive exclusion prompting.
- Five regression tests cover invoice parsing, payload normalization and image
  priority; all pass. All Python files compile and `git diff --check` is clean.

## Latest round results
g7 +11774, g8 +5893, g9 +1606, g10 +17168, g11 +4025, g12 -6548, g13 -1052,
g14 -360, g15 -6262, g16 0, g17 -12302, g18 +6490, g19 +10423, g20 -21330,
g21 -1815, g22 +8079. Total -3986, 6th of 17. Games 18-19 scored +16914 combined, but g20
exposed a whole-line betterment bug and g21 exposed remaining aged-electronics
overpricing.

## Current risks
1. Round-by-round retuning has been costly. Including game 17, 0.90/1.00 remains
   the best tested global pair. Freeze the multipliers; change only estimator
   mechanisms that generalize across categories and holdout rounds.
2. Estimates are weakly informative per line (t/estimate spans 0.14-2.11), so no
   global multiplier can be right often. Needs uncertainty-aware per-line pricing.
3. Losses in g12/g13/g15 all came from the acceptance limit sitting under t and
   paying the 0.5a wrongful-rejection penalty.
4. 29-line case took 40.2s of the 60s window. Preliminary-first submission and
   the disabled-by-default refinement protect availability.
5. `cases/` remains a Desktop symlink, but `CASES_DIR` is now supported for a
   portable deployment.
6. Game 20 marked an upgraded but covered AC replacement as excluded while still
   estimating a EUR 1300 baseline. The validator erased it to 0/0, costing EUR
   24756 on that line. Related exclusions with a positive baseline are now
   preserved as uncertain, and the prompt requires partial-betterment pricing.
7. Game 21 estimated an aged laptop diagnostic/repair at EUR 60/500 versus hidden
   upper bounds near EUR 11/166. Portable-electronics priors now cap uneconomic
   repairs at depreciated device value.
8. Game 22 won +8079 after the fixes. Its one invoice line showed quantity 3 and
   an estimate that may have reflected one installed unit; retain this as a
   quantity-arithmetic follow-up, but do not retune immediately after the win.

## Decisions
- Always keep the preliminary payload when refinement fails, is late, or is not
  demonstrably better.
- Broad per-category priors are now in the estimator prompt. The sample is still
  too small for narrow independent priors; continue with partial pooling and
  chronological validation.
