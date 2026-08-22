"""Hierarchical category calibration of our fair-value estimates.

Each broad category gets a multiplier learned from completed rounds, shrunk
towards the global multiplier so a category with three observations cannot move
production pricing.  ``PRIOR_WEIGHT`` is the number of pseudo-observations of
the global value mixed into every category.
"""

from __future__ import annotations

import math
import statistics as st
from dataclasses import dataclass
from pathlib import Path

import categories as C
import counterfactual as cf
import invoice_lines as il

PRIOR_WEIGHT = 12.0
CASES = Path(__file__).resolve().parent / "cases"


@dataclass(frozen=True)
class Observation:
    game: int
    index: int
    category: str
    estimate: float
    threshold: float


def observations(rounds) -> list[Observation]:
    out = []
    for g, r in sorted(rounds.items()):
        case = CASES / f"case_{g:02d}"
        lines = il.parse(case) if case.exists() else {}
        thresholds = cf.thresholds_at(r.facts, 0.5)
        for i, f in r.facts.items():
            e = r.est.get(i)
            if not e or not e.covered or e.reference <= 0 or not f.bounded or thresholds[i] <= 0:
                continue
            desc = lines[i].description if i in lines else ""
            out.append(Observation(g, i, C.classify(desc), e.reference, thresholds[i]))
    return out


def fit(obs: list[Observation], prior_weight: float = PRIOR_WEIGHT) -> dict[str, float]:
    """Category multipliers on the log scale, shrunk towards the global value."""
    if not obs:
        return {}
    logs = [math.log(o.threshold / o.estimate) for o in obs]
    global_log = st.median(logs)
    by_cat: dict[str, list[float]] = {}
    for o, l in zip(obs, logs):
        by_cat.setdefault(o.category, []).append(l)
    out = {"__global__": math.exp(global_log)}
    for cat, values in by_cat.items():
        n = len(values)
        shrunk = (n * st.median(values) + prior_weight * global_log) / (n + prior_weight)
        out[cat] = math.exp(shrunk)
    return out


def multiplier(table: dict[str, float], category: str) -> float:
    if not table:
        return 1.0
    return table.get(category, table.get("__global__", 1.0))


def line_categories(game_id: int) -> dict[int, str]:
    case = CASES / f"case_{game_id:02d}"
    if not case.exists():
        return {}
    return {i: C.classify(l.description) for i, l in il.parse(case).items()}
