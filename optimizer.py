"""Choose the charge and the acceptance limit by expected payoff, not by multiplier.

The two prices solve different problems and are additively separable in the
score: our income depends only on our charge, our cost only on our limit. A
single multiplier applied to a point estimate forces them to share an error.

Issuer.  A charge at or below the hidden threshold is paid by every opponent. A
charge above it earns only from the opponents whose own acceptance limit clears
it, and only up to ``cap = max(2000, 4t)``. There is no penalty for a rejected
charge, so:

    E[income(a)] = mean over posterior t of
                     N * a                              if a <= t
                     acceptors(a) * min(a, cap(t))      if a > t

Reviewer.  Accepting an opponent charge ``x`` costs ``x`` when it is fair and
``min(x, cap)`` when it is not; rejecting a fair charge costs ``1.5x`` and
rejecting a fraudulent one costs nothing. Accept exactly while

    E[x*1(T>=x) + min(x,cap(T))*1(T<x)]  <  1.5 * x * P(T >= x)

which reduces to ``P(T >= x) > 2/3`` whenever the cap does not bind. The limit is
the largest ``x`` that still satisfies it, and that is a quantile of the
posterior rather than its centre.
"""

from __future__ import annotations

import math
import statistics as st
from dataclasses import dataclass

import counterfactual as cf

OPPONENTS = 16
PENALTY = 1.5

# How far above the central estimate a charge may go. The payoff has no downside
# for over-charging, so an unconstrained optimiser will chase the fraud lottery
# on every line and give up the guaranteed 16x payment of a fair charge. A
# leave-one-issuer-out test says the replay handles aggressive charges honestly
# (96% of 38,480 held-out accept/reject decisions predicted correctly, with
# predicted and realised acceptance rates within about a point in every band), so
# that trade really is a losing one rather than an artefact of the harness.
MAX_CHARGE_MULTIPLE = 1.6
MIN_CHARGE = 50.0


@dataclass(frozen=True)
class Decision:
    charge: float
    limit: float
    expected_income: float
    fair_probability: float


def _candidate_charges(estimate: float, samples: list[float]) -> list[float]:
    """Posterior quantiles, the floor, and the round numbers worth testing."""
    ceiling = MAX_CHARGE_MULTIPLE * estimate
    grid = {MIN_CHARGE}
    for value in samples:
        if 0 < value <= ceiling:
            grid.add(round(value, 2))
    for multiple in (0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6):
        value = multiple * estimate
        if 0 < value <= ceiling:
            grid.add(round(value, 2))
    return sorted(grid)


def fair_probability(model, calibration, estimate: float, category: str, x: float) -> float:
    """P(charge x is fair), corrected by what earlier rounds actually did.

    The fitted posterior is well shaped but over-dispersed in the upper tail: at
    its nominal 0.7 quantile only about 9% of historical charges were really
    fair, not 30%. Feeding the raw posterior to the optimiser makes aggressive
    charges look far better than they are, which is precisely how the first
    version of this optimiser lost 257k in rolling-origin replay. The calibration
    grid is measured chronologically, so this substitution is the decision-
    relevant correction rather than a second guess at the distribution.
    """
    raw = model.p_at_least(estimate, category, x)
    if calibration is None:
        return raw
    return calibration.realised(1.0 - raw)


def expected_income(charge: float, model, calibration, acceptance, estimate: float,
                    category: str, opponents: int = OPPONENTS) -> float:
    if charge <= 0 or estimate <= 0:
        return 0.0
    p_fair = fair_probability(model, calibration, estimate, category, charge)
    ratio = charge / estimate
    # The fraud branch must use acceptance conditioned on the charge really being
    # fraudulent; the pooled rate is contaminated by fair charges, which are
    # accepted much more often.
    acceptors = acceptance.expected_acceptors(ratio, opponents) if acceptance else opponents * 0.20
    samples = model.samples(estimate, category)
    below = [t for t in samples if t < charge]
    fraud_receipt = st.mean([min(charge, cf.cap_for(t)) for t in below]) if below else charge
    return opponents * charge * p_fair + acceptors * fraud_receipt * (1.0 - p_fair)


def best_charge(estimate: float, model, calibration, acceptance, category: str,
                opponents: int = OPPONENTS) -> tuple[float, float]:
    """The charge maximising calibrated expected income."""
    if estimate <= 0:
        return MIN_CHARGE, 0.0
    samples = model.samples(estimate, category)
    best_value, best_amount = -1.0, MIN_CHARGE
    for candidate in _candidate_charges(estimate, samples):
        value = expected_income(candidate, model, calibration, acceptance,
                                estimate, category, opponents)
        if value > best_value:
            best_value, best_amount = value, candidate
    return best_amount, best_value


def _accepting_is_cheaper(x: float, p_fair: float, samples: list[float]) -> bool:
    """Is accepting a charge of x cheaper in expectation than rejecting it?

    Accepting costs x when the charge is fair and min(x, cap) when it is not;
    rejecting costs 1.5x only when it was fair. With the cap out of the way this
    is exactly P(fair) > 2/3.
    """
    below = [t for t in samples if t < x]
    fraud_receipt = st.mean([min(x, cf.cap_for(t)) for t in below]) if below else x
    accept = p_fair * x + (1.0 - p_fair) * fraud_receipt
    reject = PENALTY * x * p_fair
    return accept < reject


def best_limit(estimate: float, model, calibration, category: str) -> float:
    """The largest charge still worth accepting, found by crossover."""
    if estimate <= 0:
        return 0.0
    samples = model.samples(estimate, category)
    limit = 0.0
    for step in range(1, 61):
        x = step * 0.05 * estimate
        p_fair = fair_probability(model, calibration, estimate, category, x)
        if _accepting_is_cheaper(x, p_fair, samples):
            limit = x
        else:
            break
    return round(limit, 2)


def decide(estimate: float, category: str, model, acceptance, calibration=None,
           opponents: int = OPPONENTS) -> Decision:
    """Price one line from its calibrated posterior."""
    if estimate <= 0:
        return Decision(charge=MIN_CHARGE, limit=0.0, expected_income=0.0, fair_probability=0.0)
    charge, income = best_charge(estimate, model, calibration, acceptance, category, opponents)
    limit = best_limit(estimate, model, calibration, category)
    return Decision(charge=round(charge, 2), limit=limit, expected_income=income,
                    fair_probability=fair_probability(model, calibration, estimate, category, charge))
