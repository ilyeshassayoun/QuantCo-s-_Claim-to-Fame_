"""Offline chronological evaluation of fair-value calibration.

The evaluator reads only saved estimates, local invoices, and cached completed
game transactions.  It never calls a model, fetches a game, or submits a
payload.  Thresholds remain interval-censored throughout: calibration uses
log-ratio intervals, estimate error is distance to an interval, and payoff is
reported as a conditional conservative sensitivity value plus its censoring
range under the repository's existing reconstructed-opponent model.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics as st
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import calibration
import counterfactual as cf
import estimates
import field_analysis as fa
from claim_runner import MIN_CHARGE

CHARGE_FRACTION = 0.90
LIMIT_FRACTION = 1.00
INF = float("inf")
STRATEGIES = ("RAW", "GLOBAL", "HIERARCHICAL")
SUMMARY_CATEGORIES = (
    "drying",
    "labor",
    "disposal",
    "materials",
    "repair_trade",
    "contents",
    "high_value_contents",
    "cleaning",
    "fees_admin",
    "electronics",
    "other",
)


class ReplayUnavailable(RuntimeError):
    """A completed game lacks enough local evidence for a reliable replay."""


@dataclass(frozen=True)
class PreparedRound:
    game_id: int
    facts: Mapping[int, fa.LineFacts]
    opponents: tuple[str, ...]
    estimate_lines: Mapping[int, estimates.Estimate]
    categories: Mapping[int, str]


@dataclass(frozen=True)
class IntervalObservation:
    game_id: int
    line_index: int
    category: str
    estimate: float
    threshold_lower: float
    threshold_upper: float


@dataclass(frozen=True)
class EstimateAssessment:
    position: str
    minimum_interval_error: float


@dataclass(frozen=True)
class LineEvaluation:
    game_id: int
    line_index: int
    category: str
    raw_estimate: float
    global_estimate: float
    hierarchical_estimate: float
    threshold_lower: float
    threshold_upper: float
    raw_assessment: EstimateAssessment
    global_assessment: EstimateAssessment
    hierarchical_assessment: EstimateAssessment

    def estimate(self, strategy: str) -> float:
        return {
            "RAW": self.raw_estimate,
            "GLOBAL": self.global_estimate,
            "HIERARCHICAL": self.hierarchical_estimate,
        }[strategy]

    def assessment(self, strategy: str) -> EstimateAssessment:
        return {
            "RAW": self.raw_assessment,
            "GLOBAL": self.global_assessment,
            "HIERARCHICAL": self.hierarchical_assessment,
        }[strategy]


@dataclass(frozen=True)
class PayoffBounds:
    lower: float
    upper: float


@dataclass(frozen=True)
class GameEvaluation:
    game_id: int
    training_games: tuple[int, ...]
    training_observations: int
    calibration_table: Mapping[str, float]
    lines: tuple[LineEvaluation, ...]
    payoff: Mapping[str, PayoffBounds]

    def minimum_interval_error(self, strategy: str) -> float:
        return sum(
            line.assessment(strategy).minimum_interval_error for line in self.lines
        )


def prepare_round(game_id: int) -> PreparedRound:
    """Load one replay round exclusively from local files and caches."""
    field_path = fa.CACHE / f"field_{game_id:02d}.json"
    if not field_path.exists():
        raise ReplayUnavailable("no cached completed-game field artifact")

    estimate_lines = estimates.load(game_id)
    if not estimate_lines:
        raise ReplayUnavailable("no saved model-estimate artifact")

    try:
        names, rows = fa.load_field(game_id)
        facts = fa.line_facts(game_id, names, rows)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ReplayUnavailable(f"cached field cannot be reconstructed: {exc}") from exc
    if not facts:
        raise ReplayUnavailable("cached field contains no invoice lines")
    if fa.US not in names:
        raise ReplayUnavailable(f"team {fa.US!r} is absent from the cached field")
    opponents = tuple(name for name in names if name != fa.US)
    if not opponents:
        raise ReplayUnavailable("cached field contains no opponents")

    try:
        line_categories = calibration.line_categories(game_id)
    except Exception as exc:
        raise ReplayUnavailable(f"local invoice categories cannot be parsed: {exc}") from exc

    missing_estimates = sorted(set(facts) - set(estimate_lines))
    if missing_estimates:
        raise ReplayUnavailable(
            f"saved estimates omit public line(s) {missing_estimates}"
        )
    missing_categories = sorted(set(facts) - set(line_categories))
    if missing_categories:
        raise ReplayUnavailable(
            f"local invoices omit category evidence for line(s) {missing_categories}"
        )

    for line_index, fact in facts.items():
        if fact.t_lo < 0 or (fact.t_hi != INF and fact.t_hi <= fact.t_lo):
            raise ReplayUnavailable(
                f"line {line_index} has invalid threshold interval "
                f"[{fact.t_lo}, {fact.t_hi})"
            )
        estimate = estimate_lines[line_index].reference
        if not math.isfinite(estimate) or estimate < 0:
            raise ReplayUnavailable(
                f"line {line_index} has invalid saved estimate {estimate!r}"
            )

    return PreparedRound(
        game_id=game_id,
        facts=facts,
        opponents=opponents,
        estimate_lines=estimate_lines,
        categories=line_categories,
    )


def training_observations(
    rounds: Mapping[int, PreparedRound], holdout_game: int
) -> list[IntervalObservation]:
    """Build fitting evidence from numeric game ids strictly below the holdout."""
    output: list[IntervalObservation] = []
    for game_id, rnd in sorted(rounds.items()):
        if game_id >= holdout_game:
            continue
        for line_index, fact in sorted(rnd.facts.items()):
            estimate = rnd.estimate_lines[line_index]
            if not estimate.covered or estimate.reference <= 0:
                continue
            # [0, +inf) proves nothing about calibration and should not add
            # category weight merely because a transaction row exists.
            if fact.t_lo <= 0 and fact.t_hi == INF:
                continue
            output.append(IntervalObservation(
                game_id=game_id,
                line_index=line_index,
                category=rnd.categories[line_index],
                estimate=estimate.reference,
                threshold_lower=fact.t_lo,
                threshold_upper=fact.t_hi,
            ))
    return output


def _log_ratio_interval(observation: IntervalObservation) -> tuple[float, float]:
    lower = (
        -INF
        if observation.threshold_lower <= 0
        else math.log(observation.threshold_lower / observation.estimate)
    )
    upper = (
        INF
        if observation.threshold_upper == INF
        else math.log(observation.threshold_upper / observation.estimate)
    )
    return lower, upper


def _minimum_log_interval_error(
    value: float, intervals: Iterable[tuple[float, float]]
) -> float:
    total = 0.0
    for lower, upper in intervals:
        if value < lower:
            total += lower - value
        elif value > upper:
            total += value - upper
    return total


def _interval_log_median(intervals: Iterable[tuple[float, float]]) -> float:
    """L1 location for censored log ratios, tied towards no adjustment.

    This is the interval analogue of the median used by ``calibration.fit``.
    Any value inside an observed interval incurs zero error.  If censoring leaves
    a range of equally good multipliers, the value closest to log(1)=0 wins.
    No interval midpoint is created.
    """
    values = list(intervals)
    informative = [pair for pair in values if pair != (-INF, INF)]
    if not informative:
        return 0.0
    candidates = {0.0}
    for lower, upper in informative:
        if math.isfinite(lower):
            candidates.add(lower)
        if math.isfinite(upper):
            candidates.add(upper)
    scored = [
        (_minimum_log_interval_error(candidate, informative), candidate)
        for candidate in candidates
    ]
    best_error = min(error for error, _candidate in scored)
    tolerance = 1e-12 * max(1.0, abs(best_error))
    minimizers = [
        candidate for error, candidate in scored
        if error <= best_error + tolerance
    ]
    return min(minimizers, key=lambda candidate: (abs(candidate), candidate))


def fit_interval_calibration(
    observations: Iterable[IntervalObservation],
    prior_weight: float = calibration.PRIOR_WEIGHT,
) -> dict[str, float]:
    """Censor-aware form of calibration.py's global/category shrinkage.

    ``calibration.fit`` uses median log ratios and shrinks each category median
    towards the global median.  This keeps that exact hierarchy, but replaces
    point ratios with interval-distance medians so unbounded evidence remains
    usable and a bracket midpoint is never asserted as truth.
    """
    values = list(observations)
    if not values:
        return {}
    global_log = _interval_log_median(
        _log_ratio_interval(observation) for observation in values
    )
    by_category: dict[str, list[IntervalObservation]] = defaultdict(list)
    for observation in values:
        by_category[observation.category].append(observation)

    table = {"__global__": math.exp(global_log)}
    for category, group in sorted(by_category.items()):
        category_log = _interval_log_median(
            _log_ratio_interval(observation) for observation in group
        )
        count = len(group)
        shrunk = (
            count * category_log + prior_weight * global_log
        ) / (count + prior_weight)
        table[category] = math.exp(shrunk)
    return table


def assess_estimate(
    estimate: float, threshold_lower: float, threshold_upper: float
) -> EstimateAssessment:
    """Position and minimum absolute error implied by [lower, upper)."""
    if estimate < threshold_lower:
        return EstimateAssessment("below", threshold_lower - estimate)
    if threshold_upper != INF and estimate >= threshold_upper:
        # At the strict upper boundary the reported zero is an infimum, just as
        # in valuation_diagnostics.py; it is not an exact observed error.
        return EstimateAssessment("above", estimate - threshold_upper)
    return EstimateAssessment("inside", 0.0)


def line_evaluations(
    rnd: PreparedRound, calibration_table: Mapping[str, float]
) -> tuple[LineEvaluation, ...]:
    global_multiplier = calibration_table.get("__global__", 1.0)
    output = []
    for line_index, fact in sorted(rnd.facts.items()):
        category = rnd.categories[line_index]
        raw = rnd.estimate_lines[line_index].reference
        global_estimate = raw * global_multiplier
        hierarchical_estimate = raw * calibration.multiplier(
            dict(calibration_table), category
        )
        output.append(LineEvaluation(
            game_id=rnd.game_id,
            line_index=line_index,
            category=category,
            raw_estimate=raw,
            global_estimate=global_estimate,
            hierarchical_estimate=hierarchical_estimate,
            threshold_lower=fact.t_lo,
            threshold_upper=fact.t_hi,
            raw_assessment=assess_estimate(raw, fact.t_lo, fact.t_hi),
            global_assessment=assess_estimate(
                global_estimate, fact.t_lo, fact.t_hi
            ),
            hierarchical_assessment=assess_estimate(
                hierarchical_estimate, fact.t_lo, fact.t_hi
            ),
        ))
    return tuple(output)


def policy_for(
    rnd: PreparedRound,
    lines: Iterable[LineEvaluation],
    strategy: str,
) -> dict[int, tuple[float, float]]:
    """Apply fixed production fractions to one set of calibrated estimates."""
    by_index = {line.line_index: line for line in lines}
    policy: dict[int, tuple[float, float]] = {}
    for line_index in rnd.facts:
        estimate = rnd.estimate_lines[line_index]
        if not estimate.covered:
            policy[line_index] = (MIN_CHARGE, 0.0)
            continue
        fair_value = max(0.0, by_index[line_index].estimate(strategy))
        policy[line_index] = (
            round(CHARGE_FRACTION * fair_value, 2),
            round(LIMIT_FRACTION * fair_value, 2),
        )
    return policy


def _threshold_test_points(
    fact: fa.LineFacts,
    own_charge: float,
    opponent_charges: Iterable[float],
) -> tuple[float, ...]:
    """All endpoints/kinks needed to bound one line's counterfactual payoff."""
    charges = [charge for charge in opponent_charges if charge > 0]
    boundaries = [own_charge, *charges, cf.CAP_FLOOR / cf.CAP_MULTIPLE]
    boundaries.extend(
        charge / cf.CAP_MULTIPLE
        for charge in [own_charge, *charges]
        if charge > cf.CAP_FLOOR
    )
    points = {fact.t_lo}
    if fact.t_hi == INF:
        largest = max([fact.t_lo, 1.0, *boundaries])
        points.add(largest + max(1.0, 0.1 * largest))
    else:
        just_below = math.nextafter(fact.t_hi, -INF)
        if just_below >= fact.t_lo:
            points.add(just_below)

    for boundary in boundaries:
        if not math.isfinite(boundary):
            continue
        for point in (
            math.nextafter(boundary, -INF),
            boundary,
            math.nextafter(boundary, INF),
        ):
            if point < fact.t_lo:
                continue
            if fact.t_hi != INF and point >= fact.t_hi:
                continue
            points.add(point)
    return tuple(sorted(points))


def _opponent_limit_extremes(
    fact: fa.LineFacts,
    opponents: Iterable[str],
    own_charge: float,
) -> tuple[dict[str, float], dict[str, float]]:
    lower_limits: dict[str, float] = {}
    upper_limits: dict[str, float] = {}
    for opponent in opponents:
        lower, upper = fa.limit_bracket(fact, opponent)
        lower_limits[opponent] = lower
        if upper == INF:
            upper_limits[opponent] = max(lower, own_charge)
        elif upper <= lower:
            upper_limits[opponent] = lower
        else:
            upper_limits[opponent] = max(
                lower, math.nextafter(upper, -INF)
            )
    return lower_limits, upper_limits


def payoff_bounds(
    rnd: PreparedRound,
    policy: Mapping[int, tuple[float, float]],
) -> PayoffBounds:
    """Conditional payoff extrema over reconstructed threshold/limit ranges.

    Thresholds vary within their public [lower, upper) intervals and opponent
    acceptance limits vary within their reconstructed brackets.  Extrema are
    additive by line.  Opponent charges and the cap rule use the existing
    counterfactual reconstruction exactly as the repository's backtests do;
    because some public opponent charges may themselves be cap-censored, these
    are sensitivity bounds conditional on that existing reconstruction, not
    claims of fully identified counterfactual payoff.
    """
    lower_total = upper_total = 0.0
    for line_index, fact in rnd.facts.items():
        own_charge, own_limit = policy[line_index]
        opponent_charges = {
            opponent: fact.charge.get(opponent, 0.0)
            for opponent in rnd.opponents
        }
        low_limits, high_limits = _opponent_limit_extremes(
            fact, rnd.opponents, own_charge
        )
        lower_values: list[float] = []
        upper_values: list[float] = []
        for threshold in _threshold_test_points(
            fact, own_charge, opponent_charges.values()
        ):
            low_income, cost = cf.line_payoff(
                own_charge,
                own_limit,
                threshold,
                opponent_charges,
                low_limits,
            )
            high_income, high_cost = cf.line_payoff(
                own_charge,
                own_limit,
                threshold,
                opponent_charges,
                high_limits,
            )
            lower_values.append(low_income - cost)
            upper_values.append(high_income - high_cost)
        lower_total += min(lower_values)
        upper_total += max(upper_values)
    return PayoffBounds(lower=lower_total, upper=upper_total)


def evaluate_holdout(
    rounds: Mapping[int, PreparedRound], holdout_game: int
) -> GameEvaluation:
    if holdout_game not in rounds:
        raise ReplayUnavailable("game was not prepared from offline evidence")
    observations = training_observations(rounds, holdout_game)
    if not observations:
        raise ReplayUnavailable("no informative earlier-game calibration observations")
    if any(observation.game_id >= holdout_game for observation in observations):
        raise AssertionError("chronology violation in calibration observations")

    table = fit_interval_calibration(observations)
    rnd = rounds[holdout_game]
    lines = line_evaluations(rnd, table)
    payoff = {
        strategy: payoff_bounds(rnd, policy_for(rnd, lines, strategy))
        for strategy in STRATEGIES
    }
    return GameEvaluation(
        game_id=holdout_game,
        training_games=tuple(sorted({observation.game_id for observation in observations})),
        training_observations=len(observations),
        calibration_table=table,
        lines=lines,
        payoff=payoff,
    )


def _fmt(value: float, *, signed: bool = False, digits: int = 2) -> str:
    if value == INF:
        return "+inf"
    if value == -INF:
        return "-inf"
    spec = f"{value:+,.{digits}f}" if signed else f"{value:,.{digits}f}"
    return spec


def _print_table(
    title: str, headers: Iterable[str], rows: Iterable[Iterable[object]]
) -> None:
    print(f"\n{title}")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)


def report_game(result: GameEvaluation) -> None:
    print(f"\nGame {result.game_id}")
    print(
        f"  training games: {list(result.training_games)} "
        f"({result.training_observations} interval observations)"
    )
    print(
        "  global multiplier: "
        f"{result.calibration_table.get('__global__', 1.0):.6f}"
    )
    relevant_categories = sorted({line.category for line in result.lines})
    print(
        "  relevant category multipliers: "
        + ", ".join(
            f"{category}="
            f"{calibration.multiplier(dict(result.calibration_table), category):.6f}"
            for category in relevant_categories
        )
    )
    for strategy in STRATEGIES:
        bounds = result.payoff[strategy]
        print(
            f"  {strategy} payoff: {_fmt(bounds.lower, signed=True)} "
            "conditional conservative; "
            f"censored range [{_fmt(bounds.lower, signed=True)}, "
            f"{_fmt(bounds.upper, signed=True)}]"
        )
        print(
            f"  {strategy} minimum interval error: "
            f"{_fmt(result.minimum_interval_error(strategy))}"
        )


def report_details(results: Iterable[GameEvaluation]) -> None:
    values = []
    for result in results:
        for line in result.lines:
            values.append((
                line.game_id,
                line.line_index,
                line.category,
                _fmt(line.raw_estimate),
                _fmt(line.global_estimate),
                _fmt(line.hierarchical_estimate),
                _fmt(line.threshold_lower),
                _fmt(line.threshold_upper),
                line.raw_assessment.position,
                _fmt(line.raw_assessment.minimum_interval_error),
                line.global_assessment.position,
                _fmt(line.global_assessment.minimum_interval_error),
                line.hierarchical_assessment.position,
                _fmt(line.hierarchical_assessment.minimum_interval_error),
            ))
    _print_table(
        "Per-line calibration diagnostics",
        (
            "game",
            "line",
            "category",
            "raw_estimate",
            "global_estimate",
            "hierarchical_estimate",
            "threshold_lower",
            "threshold_upper",
            "raw_position",
            "raw_min_interval_error",
            "global_position",
            "global_min_interval_error",
            "hierarchical_position",
            "hierarchical_min_interval_error",
        ),
        values,
    )


def _strategy_summary(
    results: list[GameEvaluation], strategy: str
) -> tuple[object, ...]:
    lower_scores = [result.payoff[strategy].lower for result in results]
    upper_scores = [result.payoff[strategy].upper for result in results]
    all_assessments = [
        line.assessment(strategy)
        for result in results
        for line in result.lines
    ]
    worst = min(results, key=lambda result: result.payoff[strategy].lower)
    errors = [assessment.minimum_interval_error for assessment in all_assessments]
    return (
        strategy,
        _fmt(sum(lower_scores), signed=True),
        _fmt(sum(upper_scores), signed=True),
        _fmt(st.median(lower_scores), signed=True),
        f"{worst.game_id} ({_fmt(worst.payoff[strategy].lower, signed=True)})",
        sum(score < 0 for score in lower_scores),
        _fmt(sum(errors)),
        _fmt(st.median(errors)),
        sum(assessment.position == "below" for assessment in all_assessments),
        sum(assessment.position == "inside" for assessment in all_assessments),
        sum(assessment.position == "above" for assessment in all_assessments),
    )


def report_summary(results: list[GameEvaluation]) -> None:
    _print_table(
        "Final strategy summary",
        (
            "strategy",
            "cumulative_payoff_conditional_conservative",
            "cumulative_payoff_upper",
            "median_payoff_conditional_conservative",
            "worst_game",
            "negative_games_conditional_conservative",
            "cumulative_min_interval_error",
            "median_min_interval_error",
            "below",
            "inside",
            "above",
        ),
        (_strategy_summary(results, strategy) for strategy in STRATEGIES),
    )

    grouped: dict[str, list[LineEvaluation]] = defaultdict(list)
    requested = set(SUMMARY_CATEGORIES)
    for result in results:
        for line in result.lines:
            # The production taxonomy also has "upgrade". Keep that category for
            # multiplier lookup, but roll unrequested labels into "other" only in
            # this requested presentation summary.
            category = line.category if line.category in requested else "other"
            grouped[category].append(line)

    rows = []
    for category in SUMMARY_CATEGORIES:
        members = grouped.get(category, [])
        for strategy in STRATEGIES:
            assessments = [line.assessment(strategy) for line in members]
            errors = [item.minimum_interval_error for item in assessments]
            rows.append((
                category,
                strategy,
                len(members),
                _fmt(sum(errors)),
                _fmt(st.median(errors)) if errors else "n/a",
                sum(item.position == "below" for item in assessments),
                sum(item.position == "inside" for item in assessments),
                sum(item.position == "above" for item in assessments),
            ))
    _print_table(
        "Category summary",
        (
            "category",
            "strategy",
            "lines",
            "cumulative_min_interval_error",
            "median_min_interval_error",
            "below",
            "inside",
            "above",
        ),
        rows,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate raw/global/hierarchical valuation calibration on strictly "
            "later cached games without network or model calls."
        )
    )
    parser.add_argument(
        "games",
        nargs="*",
        type=int,
        help="holdout game ids (default: every locally cached completed game)",
    )
    parser.add_argument(
        "--details",
        action="store_true",
        help="also print the internal per-line interval diagnostics",
    )
    args = parser.parse_args(argv)
    if any(game_id <= 0 for game_id in args.games):
        parser.error("game ids must be positive integers")
    args.games = sorted(set(args.games))
    return args


def run(games: Iterable[int]) -> tuple[list[GameEvaluation], dict[int, str]]:
    requested = sorted(set(games))
    if not requested:
        requested = fa.available_games()
    if not requested:
        return [], {}

    maximum = max(requested)
    load_ids = sorted(
        set(requested)
        | {game_id for game_id in fa.available_games() if game_id <= maximum}
    )
    rounds: dict[int, PreparedRound] = {}
    unavailable: dict[int, str] = {}
    for game_id in load_ids:
        try:
            rounds[game_id] = prepare_round(game_id)
        except ReplayUnavailable as exc:
            unavailable[game_id] = str(exc)

    results: list[GameEvaluation] = []
    skipped: dict[int, str] = {}
    for game_id in requested:
        if game_id not in rounds:
            skipped[game_id] = unavailable.get(
                game_id, "offline replay data is unavailable"
            )
            continue
        try:
            results.append(evaluate_holdout(rounds, game_id))
        except ReplayUnavailable as exc:
            skipped[game_id] = str(exc)
    return results, skipped


def report(
    results: list[GameEvaluation],
    skipped: Mapping[int, str],
    *,
    details: bool = False,
) -> None:
    print("Offline chronological calibration evaluation")
    print(
        "  Calibration and error metrics use threshold intervals [lower, upper); "
        "+inf is unbounded. No threshold midpoint is used."
    )
    print(
        "  Payoff is not point-identified. Required payoff summaries use the "
        "conditional conservative sensitivity value under the existing reconstructed-"
        "opponent model; censoring-sensitive upper values are shown beside it."
    )
    print(
        f"  Pricing is fixed at charge={CHARGE_FRACTION:.2f}, "
        f"limit={LIMIT_FRACTION:.2f}, excluded-line floor={MIN_CHARGE:.2f}."
    )
    for game_id, reason in sorted(skipped.items()):
        print(f"  SKIP game {game_id}: {reason}")
    for result in results:
        report_game(result)
    if details and results:
        report_details(results)
    if results:
        report_summary(results)
    else:
        print("\nNo requested game had both reliable replay data and earlier training evidence.")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results, skipped = run(args.games)
    report(results, skipped, details=args.details)
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
