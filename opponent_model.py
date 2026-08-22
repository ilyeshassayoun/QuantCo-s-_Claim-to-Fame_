"""How likely the field is to accept a charge of a given size.

Every public accept/reject decision is a censored observation of one opponent's
acceptance limit: an acceptance proves that limit was at or above the charge, a
rejection proves it was below. Pooled across teams and lines, that gives the
survival curve P(accept | charge), which is exactly the term the issuer's
expected income needs for the fraudulent branch -- a charge above the threshold
only earns from the opponents whose limit clears it.

The curve must be non-increasing in the charge. Isotonic regression via
pool-adjacent-violators enforces that without assuming a functional form, and it
is a dozen lines of stdlib.

Charges are normalised by our own estimate for the line, because that is the only
scale available at submission time.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field


@dataclass
class AcceptanceCurve:
    """Non-increasing P(accept) as a function of charge / our estimate."""

    xs: list[float] = field(default_factory=list)
    ps: list[float] = field(default_factory=list)
    n: int = 0

    def probability(self, ratio: float) -> float:
        if not self.xs:
            # No evidence: fall back to the long-run field acceptance rate.
            return 0.25
        position = bisect.bisect_right(self.xs, ratio)
        if position == 0:
            return self.ps[0]
        return self.ps[position - 1]

    def expected_acceptors(self, ratio: float, opponents: int = 16) -> float:
        return opponents * self.probability(ratio)


def _pava(points: list[tuple[float, float]]) -> tuple[list[float], list[float]]:
    """Pool adjacent violators, producing a non-increasing step function."""
    xs = [x for x, _ in points]
    blocks: list[list[float]] = []   # [sum, count, x_start]
    for _, y in points:
        blocks.append([y, 1.0])
        # Merge while the previous block is *below* this one (violates decrease).
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    fitted: list[float] = []
    for total, count in blocks:
        fitted.extend([total / count] * int(count))
    return xs, fitted


def fit(rounds, estimates_by_game=None, team_to_skip: str = "harissa eagles",
        only: str = "all") -> AcceptanceCurve:
    """Fit the pooled acceptance curve from completed rounds.

    ``rounds`` maps game id to an ``evaluate.Round``. Only opponents' decisions on
    other teams' charges are used, so the curve describes the field we face.

    ``only`` selects which decisions to learn from: ``"all"``, ``"fair"`` (the
    charge was at or below the threshold) or ``"fraud"`` (it was above). The
    distinction matters and is easy to miss. Reviewers' limits track the true
    threshold, so a fraudulent charge is accepted far less often than a fair
    charge of the same nominal size -- at 2.5x our estimate and above, 12% versus
    23%. An issuer weighing an over-charge needs ``"fraud"``; using the pooled
    rate there inflates the value of the fraud branch.
    """
    import counterfactual as cf

    points: list[tuple[float, float]] = []
    for game, rnd in sorted(rounds.items()):
        try:
            names, rows = _load(game)
        except FileNotFoundError:
            continue
        thresholds = cf.thresholds_at(rnd.facts, 0.5) if only != "all" else {}
        for row in rows:
            index = row["line_item_index"]
            fact = rnd.facts.get(index)
            estimate = rnd.est.get(index)
            if fact is None or estimate is None or estimate.reference <= 0:
                continue
            if row["reviewer"] == team_to_skip:
                continue          # our own decisions say nothing about the field
            charge = fact.charge.get(row["issuer"], 0.0)
            if charge <= 0:
                continue
            if only != "all":
                was_fair = charge <= thresholds.get(index, 0.0)
                if (only == "fair") != was_fair:
                    continue
            points.append((charge / estimate.reference, 1.0 if row["accepted"] else 0.0))
    if not points:
        return AcceptanceCurve()
    points.sort(key=lambda pair: pair[0])
    xs, ps = _pava(points)
    # Collapse to the distinct x values to keep lookups small.
    out_x: list[float] = []
    out_p: list[float] = []
    for x, p in zip(xs, ps):
        if out_x and abs(out_x[-1] - x) < 1e-9:
            out_p[-1] = p
        else:
            out_x.append(x)
            out_p.append(p)
    return AcceptanceCurve(xs=out_x, ps=out_p, n=len(points))


def _load(game: int):
    import field_analysis as fa

    return fa.load_field(game)
