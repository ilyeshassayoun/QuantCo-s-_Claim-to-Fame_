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


def cvar(values: list[float], tail: float = 0.10) -> float:
    """Mean of the worst ``tail`` fraction of rounds.

    The worst single round is one draw and moves with luck; the average of the
    worst decile is what a downside-controlled comparison should be judged on.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    count = max(1, int(round(tail * len(ordered))))
    return st.mean(ordered[:count])


def summarize(scores: dict[int, float]) -> dict:
    v = list(scores.values())
    if not v:
        return {}
    return {
        "total": sum(v),
        "median": st.median(v),
        "worst": min(v),
        "best": max(v),
        "cvar10": cvar(v, 0.10),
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


def split_round(rnd: Round, policy, scenario="central") -> tuple[float, float]:
    """(issuer income, reviewer cost) for one round under a policy.

    The two sides are separable and answer different questions, so a candidate
    that trades a large income gain for a larger cost increase should not be able
    to hide inside a single net figure.
    """
    import field_analysis as fa_mod

    tpos, lpos = SCENARIOS[scenario]
    thresholds = cf.thresholds_at(rnd.facts, tpos)
    lines = policy(rnd.est, rnd.facts.keys())
    income = cost = 0.0
    for index, fact in rnd.facts.items():
        charge, limit = lines.get(index, (0.0, 0.0))
        opp_charges = {o: fact.charge.get(o, 0.0) for o in rnd.opponents}
        opp_limits = {o: fa_mod.limit_point(fact, o, lpos) for o in rnd.opponents}
        got, paid = cf.line_payoff(charge, limit, thresholds[index], opp_charges, opp_limits)
        income += got
        cost += paid
    return income, cost


def compare(candidate, baseline, rounds=None, min_train: int = 8,
            candidate_factory=None, baseline_factory=None) -> dict:
    """Full rolling-origin comparison against the promotion gate.

    ``candidate``/``baseline`` are policies; pass a factory instead when the
    policy has to be refitted on each round's history. The gate the roadmap sets
    is a positive central delta *and* a non-negative delta once the single best
    round is removed, so both are reported.
    """
    rounds = rounds or load_rounds()
    order = sorted(rounds)
    deltas, cand_scores, base_scores = [], {}, {}
    income_delta = cost_delta = 0.0
    pessimistic_delta = 0.0
    for position, game in enumerate(order):
        if position < min_train:
            continue
        train = {g: rounds[g] for g in order[:position]}
        cand = candidate_factory(train) if candidate_factory else candidate
        base = baseline_factory(train) if baseline_factory else baseline
        c = score_round(rounds[game], cand)
        b = score_round(rounds[game], base)
        pessimistic_delta += (
            score_round(rounds[game], cand, "t low / opp tight")
            - score_round(rounds[game], base, "t low / opp tight")
        )
        cand_scores[game], base_scores[game] = c, b
        deltas.append(c - b)
        ci, cc = split_round(rounds[game], cand)
        bi, bc = split_round(rounds[game], base)
        income_delta += ci - bi
        cost_delta += cc - bc
    low, high = paired_bootstrap(deltas)
    summary = {
        "candidate": summarize(cand_scores),
        "baseline": summarize(base_scores),
        "delta_total": sum(deltas),
        "delta_median": st.median(deltas) if deltas else 0.0,
        "delta_ex_best": sum(sorted(deltas)[:-1]) if deltas else 0.0,
        "delta_ci_low": low,
        "delta_ci_high": high,
        "rounds_helped": sum(d > 1 for d in deltas),
        "rounds_hurt": sum(d < -1 for d in deltas),
        "income_delta": income_delta,
        "cost_delta": cost_delta,
        "delta_worst": (
            summarize(cand_scores).get("worst", 0.0)
            - summarize(base_scores).get("worst", 0.0)
        ),
        "delta_cvar10": (
            summarize(cand_scores).get("cvar10", 0.0)
            - summarize(base_scores).get("cvar10", 0.0)
        ),
        "pessimistic_delta": pessimistic_delta,
        "deltas": deltas,
    }
    # A policy cannot be promoted by average score while worsening the failure
    # modes that decide the competition. The gate explicitly protects the worst
    # round, lower tail, and pessimistic censoring scenario.
    summary["passes_gate"] = passes_promotion_gate(summary)
    return summary


def passes_promotion_gate(summary: dict) -> bool:
    """Require profit and downside improvements before production promotion."""
    return all((
        summary["delta_total"] > 0,
        summary["delta_ex_best"] >= 0,
        summary["delta_worst"] >= 0,
        summary["delta_cvar10"] >= 0,
        summary["pessimistic_delta"] >= 0,
    ))


def paired_bootstrap(deltas: list[float], draws: int = 4000, seed: int = 11,
                     alpha: float = 0.10) -> tuple[float, float]:
    """Round-level paired bootstrap of the cumulative delta.

    Paired because both policies are scored on the *same* rounds against the same
    field, so the per-round difference is the unit of evidence and the enormous
    round-to-round variance cancels.
    """
    import random

    if not deltas:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(deltas)
    totals = sorted(sum(rng.choice(deltas) for _ in range(n)) for _ in range(draws))
    return totals[int(alpha / 2 * draws)], totals[int((1 - alpha / 2) * draws)]


def render(summary: dict, label: str = "candidate") -> str:
    c, b = summary["candidate"], summary["baseline"]
    lines = [
        f"{label} vs baseline over {c.get('rounds', 0)} holdout rounds",
        f"  {'':<26}{'candidate':>13}{'baseline':>13}",
        f"  {'total':<26}{c['total']:>13,.0f}{b['total']:>13,.0f}",
        f"  {'median round':<26}{c['median']:>13,.0f}{b['median']:>13,.0f}",
        f"  {'worst round':<26}{c['worst']:>13,.0f}{b['worst']:>13,.0f}",
        f"  {'CVaR 10%':<26}{c['cvar10']:>13,.0f}{b['cvar10']:>13,.0f}",
        f"  {'negative rounds':<26}{c['negatives']:>13}{b['negatives']:>13}",
        f"  {'total excluding best':<26}{c['ex_best']:>13,.0f}{b['ex_best']:>13,.0f}",
        "",
        f"  delta total            {summary['delta_total']:>+13,.0f}",
        f"  delta median           {summary['delta_median']:>+13,.0f}",
        f"  delta excluding best   {summary['delta_ex_best']:>+13,.0f}",
        f"  delta worst round      {summary['delta_worst']:>+13,.0f}",
        f"  delta CVaR 10%         {summary['delta_cvar10']:>+13,.0f}",
        f"  pessimistic delta      {summary['pessimistic_delta']:>+13,.0f}",
        f"  paired bootstrap 90%   {summary['delta_ci_low']:>+13,.0f} .. {summary['delta_ci_high']:+,.0f}",
        f"  issuer income delta    {summary['income_delta']:>+13,.0f}",
        f"  reviewer cost delta    {summary['cost_delta']:>+13,.0f}",
        f"  rounds helped / hurt   {summary['rounds_helped']:>6} / {summary['rounds_hurt']}",
        "",
        f"  PROMOTION GATE: {'PASS' if summary['passes_gate'] else 'FAIL'}"
        f"   (also requires non-negative worst-round, CVaR, and pessimistic deltas)",
    ]
    return "\n".join(lines)
