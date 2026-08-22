"""Exact reconstruction of completed rounds from public transaction records.

Everything here is derived from settled public rows, so a reconstructed score
matches the official leaderboard cell exactly (verified to 0.00 on games 1-24).
Charges, acceptance limits, and hidden thresholds are only ever *bracketed*: the
public ``amount`` is an issuer receipt, which equals the submitted charge except
when the secret cap binds.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

CACHE = Path(__file__).resolve().parent / "backtest_cache"
US = "harissa eagles"
INF = float("inf")


def load_field(game_id: int) -> tuple[list[str], list[dict]]:
    blob = json.loads((CACHE / f"field_{game_id:02d}.json").read_text())
    return blob["names"], blob["rows"]


def available_games() -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in CACHE.glob("field_*.json"))


def team_scores(rows) -> dict[str, float]:
    """Official per-team score of a round, exactly as the leaderboard computes it.

    An issuer receives ``amount``.  A reviewer pays ``amount`` when it accepted
    and ``1.5 * amount`` when it rejected a charge that was nevertheless fair
    (the extra half is the lawyer penalty; a rightful rejection settles at 0).
    """
    score: dict[str, float] = defaultdict(float)
    for r in rows:
        score[r["issuer"]] += r["amount"]
        score[r["reviewer"]] -= r["amount"] if r["accepted"] else 1.5 * r["amount"]
    return dict(score)


def team_scores_split(rows) -> dict[str, tuple[float, float]]:
    """(issuer income, reviewer cost) per team; score is income - cost."""
    income: dict[str, float] = defaultdict(float)
    cost: dict[str, float] = defaultdict(float)
    for r in rows:
        income[r["issuer"]] += r["amount"]
        cost[r["reviewer"]] += r["amount"] if r["accepted"] else 1.5 * r["amount"]
    return {t: (income[t], cost[t]) for t in set(income) | set(cost)}


def score_by_line(rows, team=US) -> dict[int, float]:
    """Per-line contribution of one team to its official round score."""
    out: dict[int, float] = defaultdict(float)
    for r in rows:
        if r["issuer"] == team:
            out[r["line_item_index"]] += r["amount"]
        if r["reviewer"] == team:
            out[r["line_item_index"]] -= r["amount"] if r["accepted"] else 1.5 * r["amount"]
    return dict(out)


@dataclass
class LineFacts:
    """What the public record proves about one invoice line of one round."""

    game: int
    index: int
    t_lo: float = 0.0          # proven: threshold >= t_lo
    t_hi: float = INF          # proven: threshold < t_hi
    charge: dict[str, float] = field(default_factory=dict)
    charge_capped: dict[str, bool] = field(default_factory=dict)
    limit_lo: dict[str, float] = field(default_factory=dict)
    limit_hi: dict[str, dict] = field(default_factory=dict)

    @property
    def bounded(self) -> bool:
        return self.t_hi < INF

    @property
    def t_mid(self) -> float:
        return self.t_lo if self.t_hi == INF else (self.t_lo + self.t_hi) / 2


def line_facts(game_id: int, names, rows) -> dict[int, LineFacts]:
    """Bracket the hidden threshold and every team's charge and limit.

    Threshold logic:
      * a rejected transaction that still paid proves ``charge <= t``;
      * a rejected transaction that paid nothing proves ``charge > t``.

    Charge logic: as issuer a team receives ``a`` from every reviewer when
    ``a <= t``, and ``min(a, cap)`` only from reviewers that accepted when
    ``a > t``.  A team whose receipts are all zero either charged zero or was
    rejected by everyone; the two are distinguished by whether any reviewer
    accepted a zero-value row.
    """
    indices = sorted({r["line_item_index"] for r in rows})
    facts = {i: LineFacts(game=game_id, index=i) for i in indices}

    as_issuer: dict[tuple[str, int], list[dict]] = defaultdict(list)
    as_reviewer: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        as_issuer[(r["issuer"], r["line_item_index"])].append(r)
        as_reviewer[(r["reviewer"], r["line_item_index"])].append(r)

    for (team, idx), issued in as_issuer.items():
        amounts = [r["amount"] for r in issued]
        top = max(amounts, default=0.0)
        if top <= 0:
            continue
        facts[idx].charge[team] = top
        # Receipts differ across reviewers only when some rejected a charge above
        # t; identical positive receipts everywhere mean the charge was fair.
        paid_despite_rejection = [r["amount"] for r in issued if not r["accepted"] and r["amount"] > 0]
        if paid_despite_rejection:
            facts[idx].t_lo = max(facts[idx].t_lo, max(paid_despite_rejection))
        rejected_unpaid = any((not r["accepted"]) and r["amount"] == 0 for r in issued)
        if rejected_unpaid:
            facts[idx].t_hi = min(facts[idx].t_hi, top)
        accepted = [r["amount"] for r in issued if r["accepted"]]
        facts[idx].charge_capped[team] = bool(accepted) and max(accepted) > top

    for (team, idx), reviewed in as_reviewer.items():
        lo, hi = 0.0, INF
        for r in reviewed:
            a = facts[idx].charge.get(r["issuer"], 0.0)
            if a <= 0:
                continue
            if r["accepted"]:
                lo = max(lo, a)
            else:
                hi = min(hi, a)
        facts[idx].limit_lo[team] = lo
        facts[idx].limit_hi[team] = {"value": hi}
    return facts


def limit_bracket(f: LineFacts, team: str) -> tuple[float, float]:
    lo = f.limit_lo.get(team, 0.0)
    hi = f.limit_hi.get(team, {}).get("value", INF)
    return lo, hi


def limit_point(f: LineFacts, team: str, position: float = 0.5) -> float:
    """A single defensible number for a team's acceptance limit.

    Only a bracket is observable: the limit sits at or above the largest charge
    the team accepted and below the smallest charge it rejected.  ``position``
    moves inside that bracket so a counterfactual can be reported as a range
    instead of a point estimate -- 0 is the pessimistic end for our own income
    (opponents accept as little as possible) and 1 the optimistic end.
    """
    lo, hi = limit_bracket(f, team)
    if hi == INF:
        return lo
    if hi <= lo:
        return lo
    return lo + position * (hi - lo)


def all_facts(games=None) -> dict[int, dict[int, LineFacts]]:
    out = {}
    for g in games or available_games():
        names, rows = load_field(g)
        out[g] = line_facts(g, names, rows)
    return out
