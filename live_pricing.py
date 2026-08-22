"""Chronological pricing context for the live runner.

Every fitted observation comes from a completed game strictly before the game
being priced. The context is built only after the preliminary estimate returns,
so it cannot delay the early model-free fallback submission.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import categories
import estimates
import field_analysis
import invoice_lines
import opponent_model
import optimizer
import threshold_model


@dataclass(frozen=True)
class PricingContext:
    threshold: threshold_model.ThresholdModel
    calibration: threshold_model.FairnessCalibration
    acceptance: opponent_model.AcceptanceCurve
    observations: int
    rounds: int

    def decide(
        self,
        estimate: float,
        description: str,
        conservative: float | None = None,
    ) -> optimizer.Decision:
        """Return a posterior decision inside the downside-tested safety band.

        The unconstrained issuer optimiser was rejected by chronological replay:
        its aggressive charges lost both total and lower-tail score. Production
        therefore lets the posterior move the charge only inside the model's
        explicit interval ``[conservative, 0.90 * central]``. On the reviewer
        side, the posterior may raise the limit above central but not lower it;
        lowering it recreated the wrongful-rejection losses in games 34–35.

        This constrained independent policy improved total, worst-round, CVaR,
        and recent-three score against the frozen 0.90/1.00 policy.
        """
        raw = optimizer.decide(
            estimate,
            categories.classify(description),
            self.threshold,
            self.acceptance,
            self.calibration,
        )
        ceiling = 0.90 * estimate
        lower = min(max(0.0, conservative or 0.0), ceiling)
        charge = min(ceiling, max(lower, raw.charge))
        limit = max(estimate, raw.limit)
        return optimizer.Decision(
            charge=round(charge, 2),
            limit=round(limit, 2),
            expected_income=raw.expected_income,
            fair_probability=raw.fair_probability,
        )


@lru_cache(maxsize=8)
def build(game_id: int, cases_root: str) -> PricingContext:
    """Fit the censored posterior and field-acceptance curve before ``game_id``."""
    root = Path(cases_root)
    rounds: dict[int, SimpleNamespace] = {}
    observations: list[threshold_model.Observation] = []
    for old_game in field_analysis.available_games():
        if old_game >= game_id:
            continue
        est = estimates.load(old_game)
        if not est:
            continue
        try:
            names, rows = field_analysis.load_field(old_game)
            facts = field_analysis.line_facts(old_game, names, rows)
        except (FileNotFoundError, ValueError, KeyError):
            continue
        rounds[old_game] = SimpleNamespace(facts=facts, est=est)
        case = root / f"case_{old_game:02d}"
        parsed = invoice_lines.parse(case) if case.exists() else {}
        for index, fact in facts.items():
            item = est.get(index)
            if item is None or not item.covered or item.reference <= 0:
                continue
            # (0, infinity) carries no threshold information.
            if fact.t_lo <= 0 and not fact.bounded:
                continue
            description = parsed[index].description if index in parsed else ""
            observations.append(threshold_model.Observation(
                game=old_game,
                index=index,
                category=categories.classify(description),
                estimate=item.reference,
                t_low=fact.t_lo,
                t_high=fact.t_hi,
            ))

    model = threshold_model.fit(observations)
    calibration = threshold_model.calibrate(model, observations)
    # Fraud-conditioned acceptance is the only relevant branch when our charge
    # exceeds the threshold. Pooled acceptance would overvalue aggressive bids.
    acceptance = opponent_model.fit(rounds, only="fraud")
    return PricingContext(
        threshold=model,
        calibration=calibration,
        acceptance=acceptance,
        observations=len(observations),
        rounds=len(rounds),
    )
