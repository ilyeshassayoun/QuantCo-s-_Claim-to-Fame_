"""Chronological walk-forward evaluation of the backtest multiplier grid.

For each replayable game, choose the charge/limit pair with the highest
cumulative payoff on strictly earlier games, then compare its holdout payoff
with fixed diagnostic strategies on that game alone.
"""

from __future__ import annotations

import statistics as st
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from backtest import CHARGE_GRID, LIMIT_GRID, estimates, game_field
from simulate import US, payoff, reconstruct

Pair = tuple[float, float]
ScoreTable = dict[Pair, float]

PRODUCTION_PAIR: Pair = (0.90, 1.00)
DIAGNOSTIC_PAIRS: tuple[Pair, ...] = (
    PRODUCTION_PAIR,
    (0.80, 1.00),
    (0.90, 0.40),
    (0.80, 0.40),
)
GRID: tuple[Pair, ...] = tuple(
    (charge_fraction, limit_fraction)
    for charge_fraction in CHARGE_GRID
    for limit_fraction in LIMIT_GRID
)
DEFAULT_GAMES = (1, 2, 3, 4, 5, 6, 7)


@dataclass(frozen=True)
class HoldoutResult:
    game_id: int
    training_games: tuple[int, ...]
    pair: Pair
    training_score: float
    holdout_score: float
    fixed_scores: tuple[float, ...]

    @property
    def production_score(self) -> float:
        return self.fixed_scores[0]

    @property
    def delta(self) -> float:
        return self.holdout_score - self.production_score


def score_game(game_id: int) -> ScoreTable | None:
    """Score every grid pair and fixed diagnostic pair on one completed game."""
    est = estimates(game_id)
    if not est:
        print(f"  game {game_id}: skipped (no estimates)")
        return None

    names, rows = game_field(game_id)
    charge, limit, t_lo, t_hi = reconstruct(names, rows)
    indices = sorted({index for _, index in charge})
    if not indices:
        print(f"  game {game_id}: skipped (no transaction data)")
        return None

    opponents = [name for name in names if name != US]
    thresholds = {
        index: (
            t_lo[index]
            if t_hi[index] == float("inf")
            else (t_lo[index] + t_hi[index]) / 2
        )
        for index in indices
    }

    # Keep every fixed diagnostic available even if a later grid edit removes it.
    pairs = tuple(dict.fromkeys((*GRID, *DIAGNOSTIC_PAIRS)))
    scores: ScoreTable = {}
    for charge_fraction, limit_fraction in pairs:
        candidate = {
            index: (
                charge_fraction * est.get(index, 0.0),
                limit_fraction * est.get(index, 0.0),
            )
            for index in indices
        }
        scores[(charge_fraction, limit_fraction)] = payoff(
            candidate, charge, limit, thresholds, opponents
        )
    return scores


def best_pair(
    score_tables: Mapping[int, Mapping[Pair, float]], game_id: int
) -> tuple[Pair, float, tuple[int, ...]] | None:
    """Select on replayable games whose numeric id is strictly below game_id."""
    training_games = tuple(sorted(game for game in score_tables if game < game_id))
    if not training_games:
        return None

    totals = {
        pair: sum(score_tables[game][pair] for game in training_games)
        for pair in GRID
    }
    # max() keeps the first pair on ties, matching backtest.py's grid-order rule.
    pair = max(GRID, key=totals.__getitem__)
    return pair, totals[pair], training_games


def walk_forward(games: Iterable[int]) -> list[HoldoutResult]:
    """Run expanding-window selection and return out-of-sample game results."""
    score_tables: dict[int, ScoreTable] = {}
    results: list[HoldoutResult] = []

    for game_id in sorted(set(games)):
        current_scores = score_game(game_id)
        if current_scores is None:
            continue

        selected = best_pair(score_tables, game_id)
        if selected is None:
            print(f"  game {game_id}: skipped (no earlier replayable training games)")
        else:
            pair, training_score, training_games = selected
            results.append(
                HoldoutResult(
                    game_id=game_id,
                    training_games=training_games,
                    pair=pair,
                    training_score=training_score,
                    holdout_score=current_scores[pair],
                    fixed_scores=tuple(
                        current_scores[fixed_pair]
                        for fixed_pair in DIAGNOSTIC_PAIRS
                    ),
                )
            )

        # The current holdout becomes training data only after it is scored.
        score_tables[game_id] = current_scores

    return results


def _summary(scores: list[float]) -> tuple[float, float, float, int, float]:
    return (
        sum(scores),
        st.median(scores),
        min(scores),
        sum(score < 0 for score in scores),
        sum(scores) - max(scores),
    )


def report(results: list[HoldoutResult]) -> None:
    if not results:
        print("\nNo game had both replay data and an earlier training game.")
        return

    print("\nWalk-forward holdouts")
    for result in results:
        charge_fraction, limit_fraction = result.pair
        print(
            f"  game {result.game_id}: train {list(result.training_games)} -> "
            f"best ({charge_fraction:.2f}, {limit_fraction:.2f}) "
            f"[{result.training_score:+.0f} train]; "
            f"test {result.holdout_score:+.0f}, "
            f"production {result.production_score:+.0f}, "
            f"delta {result.delta:+.0f}"
        )
        print(
            "    fixed: "
            + "  ".join(
                f"{charge_fraction:.2f}/{limit_fraction:.2f} {score:+.0f}"
                for (charge_fraction, limit_fraction), score in zip(
                    DIAGNOSTIC_PAIRS, result.fixed_scores
                )
            )
        )

    tuned = _summary([result.holdout_score for result in results])
    production = _summary([result.production_score for result in results])
    labels = ("total", "median", "worst", "negative games", "excluding best")
    print(f"\n{'':>18}{'walk-forward':>15}{'production':>15}{'delta':>15}")
    for position, label in enumerate(labels):
        if label == "negative games":
            print(
                f"{label:>18}{int(tuned[position]):>15d}"
                f"{int(production[position]):>15d}"
                f"{int(tuned[position] - production[position]):>+15d}"
            )
        else:
            print(
                f"{label:>18}{tuned[position]:>15.0f}"
                f"{production[position]:>15.0f}"
                f"{tuned[position] - production[position]:>+15.0f}"
            )

    print("\nFixed-strategy cumulative totals")
    for position, (charge_fraction, limit_fraction) in enumerate(DIAGNOSTIC_PAIRS):
        total = sum(result.fixed_scores[position] for result in results)
        print(f"  {charge_fraction:.2f}/{limit_fraction:.2f}: {total:+.0f}")


def main() -> None:
    games = [int(value) for value in sys.argv[1:]] or list(DEFAULT_GAMES)
    report(walk_forward(games))


if __name__ == "__main__":
    main()
