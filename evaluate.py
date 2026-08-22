"""Score candidate pricing policies on completed rounds, with sensitivity.

Nothing here is allowed to see a round's own outcome when it builds that round's
submission: a policy receives only our model estimates for the round plus
whatever it was calibrated on beforehand.  Counterfactual scores are reported
across the threshold bracket and across the opponents' acceptance-limit
brackets, because both are ranges rather than known numbers.
"""

from __future__ import annotations

import statistics as st
from dataclasses import dataclass

import counterfactual as cf
import estimates
import field_analysis as fa

# Threshold position, opponent-limit position.  The middle case is the headline;
# the corners bracket how much the reconstruction itself could be moving a result.
SCENARIOS = {
    "central": (0.5, 0.5),
    "t low / opp tight": (0.02, 0.0),
    "t high / opp loose": (0.98, 1.0),
    "t low / opp loose": (0.02, 1.0),
    "t high / opp tight": (0.98, 0.0),
}


@dataclass
class Round:
    game: int
    names: list
    facts: dict
    opponents: list
    est: dict


def load_rounds(games=None) -> dict[int, Round]:
    out = {}
    for g in games or fa.available_games():
        est = estimates.load(g)
        if not est:
            continue
        names, rows = fa.load_field(g)
        facts = fa.line_facts(g, names, rows)
        out[g] = Round(g, names, facts, [n for n in names if n != fa.US], est)
    return out


def score_round(rnd: Round, policy, scenario="central") -> float:
    tpos, lpos = SCENARIOS[scenario]
    thresholds = cf.thresholds_at(rnd.facts, tpos)
    lines = policy(rnd.est, rnd.facts.keys())
    return cf.game_payoff(lines, rnd.facts, rnd.opponents, thresholds, lpos)


def score_round_by_line(rnd: Round, policy, scenario="central") -> dict[int, float]:
    tpos, lpos = SCENARIOS[scenario]
    thresholds = cf.thresholds_at(rnd.facts, tpos)
    lines = policy(rnd.est, rnd.facts.keys())
    return cf.game_payoff_by_line(lines, rnd.facts, rnd.opponents, thresholds, lpos)


def summarize(scores: dict[int, float]) -> dict:
    v = list(scores.values())
    if not v:
        return {}
    return {
        "total": sum(v),
        "median": st.median(v),
        "worst": min(v),
        "best": max(v),
        "negatives": sum(x < 0 for x in v),
        "ex_best": sum(v) - max(v),
        "rounds": len(v),
    }


def evaluate(policy, rounds=None, scenario="central") -> dict:
    rounds = rounds or load_rounds()
    return summarize({g: score_round(r, policy, scenario) for g, r in rounds.items()})


def bootstrap_total(scores: dict[int, float], draws: int = 2000, seed: int = 7):
    """Round-level bootstrap of the cumulative total (rounds are independent)."""
    import random

    rng = random.Random(seed)
    v = list(scores.values())
    n = len(v)
    totals = sorted(sum(rng.choice(v) for _ in range(n)) for _ in range(draws))
    return totals[int(0.05 * draws)], totals[int(0.5 * draws)], totals[int(0.95 * draws)]


def rolling_origin(policy_factory, rounds=None, min_train: int = 6, scenario="central"):
    """Score each round with a policy calibrated only on strictly earlier rounds.

    ``policy_factory(train_rounds) -> policy`` must not look at anything from the
    round being scored except our own estimates for it.
    """
    rounds = rounds or load_rounds()
    order = sorted(rounds)
    out = {}
    for k, g in enumerate(order):
        if k < min_train:
            continue
        train = {h: rounds[h] for h in order[:k]}
        out[g] = score_round(rounds[g], policy_factory(train), scenario)
    return out
