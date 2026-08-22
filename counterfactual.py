"""Score a candidate (charge, limit) policy against a completed round's real field.

Payoff rules recovered from the public record:

* a charge ``a <= t`` is fair and the reviewer always pays it -- ``a`` if it
  accepted, ``1.5 * a`` if it rejected (the extra half is the lawyer penalty and
  goes to nobody);
* a charge ``a > t`` is fraudulent: an accepting reviewer pays ``min(a, cap)``
  and a rejecting reviewer pays nothing;
* ``cap = max(2000, 4 * t)``.  Verified against every bounded line: no receipt
  exceeds it, and two lines pin it exactly (game 19 line 4 settled four teams at
  3848.48 = 4t, game 22 line 1 settled nine teams at the 2000 floor).

Because ``cap >= 4t > t``, any charge above the cap is necessarily fraudulent,
so rejecting it is always free.
"""

from __future__ import annotations

import field_analysis as fa

CAP_FLOOR = 2000.0
CAP_MULTIPLE = 4.0
PENALTY = 1.5


def cap_for(t: float) -> float:
    return max(CAP_FLOOR, CAP_MULTIPLE * t)


def line_payoff(a: float, b: float, t: float, opp_charges, opp_limits) -> tuple[float, float]:
    """(issuer income, reviewer cost) for one line against one field of opponents."""
    cap = cap_for(t)
    income = 0.0
    if a > 0:
        for opp in opp_charges:
            if a <= t:
                income += a
            elif a <= opp_limits.get(opp, 0.0):
                income += min(a, cap)
    cost = 0.0
    for opp, aj in opp_charges.items():
        if aj <= 0:
            continue
        if aj <= t:
            cost += aj if aj <= b else PENALTY * aj
        elif aj <= b:
            cost += min(aj, cap)
    return income, cost


def game_payoff(policy, facts, opponents, thresholds, limit_position: float = 0.5) -> float:
    """Net score of ``policy`` ({index: (charge, limit)}) over one whole game."""
    return sum(game_payoff_by_line(policy, facts, opponents, thresholds, limit_position).values())


def game_payoff_by_line(policy, facts, opponents, thresholds, limit_position: float = 0.5) -> dict[int, float]:
    out = {}
    for idx, f in facts.items():
        a, b = policy.get(idx, (0.0, 0.0))
        t = thresholds[idx]
        opp_charges = {o: f.charge.get(o, 0.0) for o in opponents}
        opp_limits = {o: fa.limit_point(f, o, limit_position) for o in opponents}
        income, cost = line_payoff(a, b, t, opp_charges, opp_limits)
        out[idx] = income - cost
    return out


def thresholds_at(facts, position: float) -> dict[int, float]:
    """Pick a threshold inside each bracket. 0 = lower bound, 1 = upper bound.

    Unbounded lines fall back to the proven lower bound, which is conservative
    for the issuer and neutral for the reviewer.
    """
    out = {}
    for idx, f in facts.items():
        if f.t_hi == float("inf"):
            out[idx] = f.t_lo
        else:
            out[idx] = f.t_lo + position * (f.t_hi - f.t_lo)
    return out


def replay(game_id: int, policy_fn, position: float = 0.5, team: str = fa.US):
    """Score a policy on one completed game. ``policy_fn(facts) -> {idx: (a, b)}``."""
    names, rows = fa.load_field(game_id)
    facts = fa.line_facts(game_id, names, rows)
    opponents = [n for n in names if n != team]
    thresholds = thresholds_at(facts, position)
    policy = policy_fn(facts)
    return game_payoff(policy, facts, opponents, thresholds), facts, thresholds
