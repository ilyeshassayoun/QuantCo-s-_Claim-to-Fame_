# Harissa Eagles — Accuracy and Profit Algorithm Roadmap

**Snapshot:** 22 August 2026, after game 28  
**Official standing:** 8th of 17, **-45,860.07**  
**Leader:** eyay, **+119,448.44**  
**Gap:** **165,308.51**

## Executive conclusion

The highest-value improvement is not another global charge multiplier. It is a
probabilistic, decision-aware pipeline that estimates a distribution for each
hidden threshold and then chooses charge and acceptance limit separately to
maximize expected game payoff.

Our completed-round benchmark found that 79% of the earlier gap to eyay came
from issuer income. Of 70 historical zero-priced lines, 65 later had a positive
threshold. Underestimation, false whole-line exclusions, and one catastrophic
large overestimate have mattered much more than small multiplier changes.

The recommended order is:

1. guarantee a submission and eliminate duplicate/stale runners;
2. construct structured line features and retrieve comparable historical lines;
3. fit an interval-censored posterior for the true threshold;
4. calibrate posterior quantiles chronologically;
5. optimize charge and limit directly against the payoff and opponent behavior;
6. use a small ensemble only on ambiguous/high-value lines;
7. promote changes only after rolling-origin profit validation.

## 1. What is already working

- Exact public transaction reconstruction now matches official round scores.
- The cap is empirically identified as `max(2000, 4t)`.
- `charge = 0.90 * central estimate` and `limit = 1.00 * central estimate`
  remain the strongest validated global baseline.
- A EUR 50 issuer floor on excluded, unrelated, and omitted lines is deployed;
  its rolling-origin replay improved 15 holdout rounds by about 11,600 points and
  worsened none.
- A low-confidence coverage critic can restore suspicious false exclusions but
  cannot erase an already priced line.
- An immediate insurance payload is now submitted before the model call. Game
  29 proved this path lands in under one second, protecting the round if the
  later model times out as it did in game 28.
- The append-only ledger, exact score attribution, sensitivity scenarios, and
  rolling-origin evaluator are the right evaluation foundation.

## 2. Binding weaknesses

### A. The estimator returns a point when the decision needs a distribution

A central estimate does not tell us the probability that a proposed charge is
fair. Charge and reviewer limit therefore inherit the same error even though
they have different payoff functions. Game 24 line 2 showed the worst version:
the estimate was roughly 4.5 times too high, so our issuer charge missed the
threshold and our reviewer limit accepted expensive fraud.

### B. Coverage and value are entangled

The model's single confidence field mixes at least four uncertainties:

- whether the event is covered;
- whether the line belongs to that event;
- whether quantity is repeated/measured or merely a bundle descriptor;
- how uncertain the market rate is.

Game 25 zeroed three generic labor/material/vehicle lines by inventing a mapping
to unrelated attic work. This was an evidence-allocation error, not a pricing
error.

### C. Historical labels are censored, not exact

Public rows usually reveal only an interval `(t_low, t_high)` for the hidden
threshold. Capped settlements also hide the original charge. Treating bracket
midpoints as truth biases calibration and makes aggressive strategies look more
certain than they are.

### D. Model self-confidence is not calibrated

Historical confidence has only weak correlation with absolute log error. It
should not directly control bids. Disagreement between independent estimates,
retrieval distance, censoring width, and category sample size are more defensible
uncertainty signals.

### E. Reliability still creates full-round risk

Game 28 timed out before a model-derived payload was saved. The new insurance
submission fixes the immediate loss mode, but multiple live watchers can still
overwrite one another with different code versions. A stale runner is a strategy
bug because the last PUT wins.

## 3. Recommended estimator

### 3.1 Structured evidence model

Parse each line into a typed record before asking for a price:

```text
trade/category
description
quantity_value, quantity_unit
quantity_basis = measured | repeated | bundle | ambiguous
unit_rate_low, unit_rate_mid, unit_rate_high
coverage_basis = full | partial | excluded | uncertain
causal_relation_probability
duplicate_probability
betterment_fraction
source evidence and conflicts
```

Compute totals deterministically as `quantity * unit rate` only for measured or
genuinely repeated work. For bundles, estimate one total. Partial betterment must
retain the like-for-like covered baseline rather than zeroing the whole line.

### 3.2 Retrieval-augmented rate estimation

Build an index of completed line items containing normalized text, trade, units,
quantity basis, case type, our historical estimate, and threshold interval.
Retrieve the nearest 5-15 comparable lines for every new line, filtering first
by compatible unit and quantity basis.

Use the retrieval set to provide:

- weighted median unit rate;
- weighted lower and upper rate quantiles;
- category sample size and retrieval distance;
- historical false-exclusion examples with similar wording.

This turns the prompt's growing manual rate-card paragraph into auditable data.
Retrieval-augmented generation is designed to combine model reasoning with an
explicit, updateable non-parametric memory; the original RAG work found more
specific and factual outputs than parametric generation alone.

### 3.3 Hierarchical interval-censored posterior

Model the hidden threshold on the log scale:

```text
log(t_i) = log(quantity-adjusted baseline_i)
         + global intercept
         + category effect
         + trade/unit effect
         + size-band effect
         + case-type effect
         + residual
```

Use partial pooling so sparse categories shrink toward the global distribution.
For a historical interval `(L_i, U_i)`, maximize the censored likelihood
`P(L_i < T_i <= U_i | features)` instead of regressing on the midpoint. Use a
point-mass or separate classifier for genuinely zero thresholds.

Start with a simple hierarchical log-normal or log-Student-t model. As a
non-parametric benchmark, Turnbull's self-consistency algorithm estimates a
distribution directly from grouped, censored, and truncated observations.

Output posterior samples or at least `P(T=0), Q10, Q25, Q50, Q75, Q90` for every
line. Store coverage probability separately from the conditional positive-value
distribution.

### 3.4 Chronological conformal calibration

Calibrate the posterior intervals only on earlier games. Conformalized quantile
regression provides finite-sample marginal coverage and adapts interval width to
heteroscedasticity. In this system, interval width should expand for unfamiliar
trades, ambiguous quantities, evidence conflicts, and sparse categories.

Because the sample is small, use broad Mondrian groups only where counts permit:
water restoration, labor, materials, contents/electronics, fees/disposal, and
excluded/partial items. Fall back to global calibration otherwise.

## 4. Profit optimizer

### 4.1 Optimize issuer charge directly

For candidate charge `a`, hidden threshold `T`, cap `C(T)`, and opponent reviewer
limit `B_j`, expected issuer income is:

```text
E[income(a)] = N * a * P(T >= a)
             + sum_j E[min(a, C(T)) * 1(T < a) * P(B_j >= a | context)]
```

where `N` is the number of opponents. Evaluate this expression over posterior
samples and a discrete candidate grid rather than forcing `a = multiplier *
point estimate`. Include quantiles, invoice totals, the cap breakpoints, the EUR
50 floor, and common field charges in the grid.

The issuer has no negative payoff from a rejected fraudulent charge, so the
objective can favor a controlled aggressive tail when opponents are likely to
accept. This should be learned and validated, never introduced as a blanket
overcharge.

### 4.2 Optimize reviewer limit separately

For an observed opponent charge `x`, acceptance has expected cost

```text
E[x * 1(T >= x) + min(x,C(T)) * 1(T < x)]
```

while rejection costs

```text
1.5 * x * P(T >= x).
```

Accept exactly when the first is smaller. When the fraud payment is effectively
`x`, this reduces to `P(T >= x) >= 2/3`. The general cap-aware calculation should
be used for production. The acceptance limit is the largest `x` satisfying that
inequality and is not necessarily the central estimate.

### 4.3 Model opponent acceptance monotonically

Every public accept/reject decision provides a censored observation of an
opponent's limit: acceptance proves `B_j >= charge`, rejection proves `B_j <
charge`. Fit `P(B_j >= a)` as a monotone decreasing function of normalized charge.

Recommended progression:

1. pooled isotonic regression by normalized charge;
2. partial pooling with team-specific random effects;
3. add broad case category and round trend only after holdout support.

Do not infer exact limits from capped receipts. Do not probe other teams during
the live window.

### 4.4 Optimize for score, not forecast error

Select models by realized counterfactual regret or expected score, not MAE alone.
Decision-focused learning and Smart Predict-then-Optimize formalize this idea:
prediction errors are weighted by the quality of the downstream decision they
induce. Here, missing a EUR 2,500 threshold by EUR 500 matters far more than the
same error on a EUR 50 line.

A practical first version does not need differentiable training: generate
posterior samples, enumerate `(charge, limit)` candidates, score them with the
exact payoff, and choose the best. Later, train the estimator with a profit-aware
surrogate once the sample is larger.

## 5. Inference-time accuracy controls

### Targeted ensemble, not full-case repetition

Run one fast structured estimate for all lines. Trigger two additional
independent estimates only when at least one is true:

- high financial exposure;
- coverage/value conflict;
- low retrieval similarity;
- quantity-basis ambiguity;
- an exclusion would otherwise zero a plausible line;
- posterior interval is unusually wide.

Aggregate numeric estimates by median on the log scale. For coverage, require
line-level affirmative evidence to exclude; disagreement produces `uncertain`
and preserves a partial/floor charge. Self-consistency research supports
aggregating independent reasoning paths, but our own gate must be judged on
chronological profit because generic benchmark gains do not guarantee contest
gains.

### Separate critics

Use narrowly scoped critics rather than one broad refinement:

1. coverage/evidence-allocation critic;
2. quantity/bundle critic;
3. high-exposure valuation critic;
4. duplicate/betterment critic.

Each critic may change only flagged fields and must leave the preliminary live
payload intact on timeout, invalid schema, disagreement, or late completion.

## 6. Reliability and deployment algorithm

Use an anytime cascade:

1. at game open, submit the deterministic EUR 50 / limit 0 insurance payload;
2. run structural parsing and retrieval locally;
3. submit the fast model result;
4. run targeted critics only with sufficient deadline reserve;
5. overwrite only changed lines that pass their quality gate;
6. stop all model work before a hard submission reserve;
7. maintain exactly one watcher with a PID/lease lock and log its code revision.

If the main model fails, a retrieval-only fallback should replace the insurance
payload where historical matches are strong. This produces a useful submission
without depending on an external model response.

## 7. Validation protocol

No production promotion should use the same game for tuning and evaluation.

For every candidate:

1. train/calibrate on games strictly before game `g`;
2. predict game `g` using only information available at its start;
3. score across lower/middle/upper threshold and opponent-limit brackets;
4. advance one game and repeat;
5. compare against the exact deployed baseline.

Report:

- cumulative score delta;
- median round delta;
- worst round and 10% CVaR;
- negative-round count;
- total excluding the best round;
- issuer-income and reviewer-cost deltas separately;
- submission success and latency percentiles;
- bootstrap uncertainty at the round level.

Promotion gate: positive central rolling-origin delta, non-negative delta after
removing the best round, no material degradation in the pessimistic censoring
scenario, and no reduction in submission reliability. With the current small
sample, prefer a paired bootstrap or sign test over claims based on one jackpot.

## 8. Ranked implementation backlog

| Priority | Improvement | Expected value | Risk |
|---|---|---:|---:|
| P0 | Single-watcher lease and code-version lock | High | Low |
| P0 | Keep immediate insurance payload | High | Low |
| P0 | Retrieval-only fallback after model timeout | High | Low-medium |
| P1 | Structured quantity/coverage/evidence schema | Very high | Medium |
| P1 | Historical line retrieval with unit compatibility | Very high | Medium |
| P1 | Interval-censored hierarchical threshold model | Very high | Medium |
| P1 | Posterior-sample charge/limit optimizer | Very high | Medium |
| P1 | Chronological conformal quantile calibration | High | Medium |
| P2 | Monotone partial-pooled opponent model | Medium-high | Medium |
| P2 | Targeted three-sample ensemble on risky lines | Medium-high | Medium |
| P2 | CVaR/DRO sensitivity layer | Medium | Medium |
| P3 | End-to-end decision-focused training | High later | High now |

## 9. What not to deploy now

- another global multiplier selected on all completed games;
- hard category or size multipliers without partial pooling;
- raw midpoint regression on threshold brackets;
- model self-confidence as a bid multiplier;
- a broad second pass that can overwrite good lines;
- opponent-specific exploits based on fewer than several informative decisions;
- any live-window probing of other teams;
- a second watcher or an unversioned restart.

## 10. Research basis

- Bruce Turnbull, *The Empirical Distribution Function with Arbitrarily Grouped,
  Censored and Truncated Data* (1976): non-parametric maximum-likelihood
  estimation from censored intervals. https://doi.org/10.1111/j.2517-6161.1976.tb01597.x
- Romano, Patterson, and Candes, *Conformalized Quantile Regression* (NeurIPS
  2019): adaptive prediction intervals with finite-sample marginal coverage.
  https://proceedings.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html
- Donti, Amos, and Kolter, *Task-based End-to-end Model Learning in Stochastic
  Optimization* (NeurIPS 2017): training probabilistic models for their ultimate
  decision objective. https://proceedings.neurips.cc/paper/2017/file/3fc2c60b5782f641f76bcefc39fb2392-Paper.pdf
- Elmachtoub and Grigas, *Smart Predict, then Optimize* (Management Science):
  decision-error loss and the SPO+ surrogate. https://doi.org/10.1287/mnsc.2020.3922
- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP
  Tasks* (NeurIPS 2020): explicit non-parametric memory combined with model
  generation. https://papers.neurips.cc/paper_files/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html
- Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language
  Models* (ICLR 2023): aggregation across diverse reasoning paths.
  https://arxiv.org/abs/2203.11171

