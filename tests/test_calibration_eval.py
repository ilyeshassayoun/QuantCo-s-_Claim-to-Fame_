from __future__ import annotations

import math
import unittest

import calibration_eval as ce
import estimates
import field_analysis as fa


def prepared_round(
    game_id: int,
    *,
    raw: float = 100.0,
    lower: float = 80.0,
    upper: float = 120.0,
    category: str = "labor",
    covered: bool = True,
) -> ce.PreparedRound:
    fact = fa.LineFacts(
        game=game_id,
        index=1,
        t_lo=lower,
        t_hi=upper,
    )
    estimate = estimates.Estimate(
        index=1,
        best=raw,
        conservative=raw,
        covered=covered,
    )
    return ce.PreparedRound(
        game_id=game_id,
        facts={1: fact},
        opponents=("opponent",),
        estimate_lines={1: estimate},
        categories={1: category},
    )


class ChronologyTests(unittest.TestCase):
    def test_training_uses_only_numeric_ids_below_the_holdout(self) -> None:
        rounds = {
            1: prepared_round(1),
            2: prepared_round(2, raw=1_000),
            4: prepared_round(4, raw=10_000),
        }

        observations = ce.training_observations(rounds, holdout_game=2)

        self.assertEqual({observation.game_id for observation in observations}, {1})

    def test_mutating_holdout_and_future_rounds_cannot_change_the_fit(self) -> None:
        before = {
            1: prepared_round(1, raw=100, lower=180, upper=math.inf),
            2: prepared_round(2, raw=100),
            3: prepared_round(3, raw=100),
        }
        after = dict(before)
        after[2] = prepared_round(2, raw=1, lower=10_000, upper=math.inf)
        after[3] = prepared_round(3, raw=1, lower=100_000, upper=math.inf)

        first = ce.fit_interval_calibration(
            ce.training_observations(before, holdout_game=2)
        )
        second = ce.fit_interval_calibration(
            ce.training_observations(after, holdout_game=2)
        )

        self.assertEqual(first, second)


class CensoredCalibrationTests(unittest.TestCase):
    @staticmethod
    def observation(lower: float, upper: float) -> ce.IntervalObservation:
        return ce.IntervalObservation(
            game_id=1,
            line_index=1,
            category="labor",
            estimate=100.0,
            threshold_lower=lower,
            threshold_upper=upper,
        )

    def test_wide_interval_ties_towards_no_adjustment_not_its_midpoint(self) -> None:
        table = ce.fit_interval_calibration([self.observation(50.0, 300.0)])

        self.assertAlmostEqual(table["__global__"], 1.0)

    def test_one_sided_intervals_contribute_without_becoming_midpoints(self) -> None:
        lower_only = ce.fit_interval_calibration([
            self.observation(200.0, math.inf)
        ])
        upper_only = ce.fit_interval_calibration([
            self.observation(0.0, 50.0)
        ])

        self.assertAlmostEqual(lower_only["__global__"], 2.0)
        self.assertAlmostEqual(upper_only["__global__"], 0.5)

    def test_fully_uninformative_training_line_is_excluded(self) -> None:
        rounds = {
            1: prepared_round(1, lower=0.0, upper=math.inf),
            2: prepared_round(2),
        }

        observations = ce.training_observations(rounds, holdout_game=2)

        self.assertEqual(observations, [])
        self.assertEqual(ce.fit_interval_calibration(observations), {})

    def test_interval_error_respects_strict_and_unbounded_upper_bounds(self) -> None:
        self.assertEqual(
            ce.assess_estimate(99.0, 100.0, 200.0),
            ce.EstimateAssessment("below", 1.0),
        )
        self.assertEqual(
            ce.assess_estimate(150.0, 100.0, 200.0),
            ce.EstimateAssessment("inside", 0.0),
        )
        self.assertEqual(
            ce.assess_estimate(200.0, 100.0, 200.0),
            ce.EstimateAssessment("above", 0.0),
        )
        self.assertEqual(
            ce.assess_estimate(10_000.0, 100.0, math.inf),
            ce.EstimateAssessment("inside", 0.0),
        )

    def test_category_interval_medians_keep_calibration_shrinkage(self) -> None:
        labor = self.observation(400.0, math.inf)
        drying = ce.IntervalObservation(
            game_id=1,
            line_index=2,
            category="drying",
            estimate=100.0,
            threshold_lower=0.0,
            threshold_upper=25.0,
        )

        table = ce.fit_interval_calibration([labor, drying])

        self.assertAlmostEqual(table["__global__"], 1.0)
        self.assertAlmostEqual(
            table["labor"],
            4.0 ** (1.0 / (1.0 + ce.calibration.PRIOR_WEIGHT)),
        )
        self.assertAlmostEqual(
            table["drying"],
            0.25 ** (1.0 / (1.0 + ce.calibration.PRIOR_WEIGHT)),
        )


class MultiplierApplicationTests(unittest.TestCase):
    def test_global_and_hierarchical_multipliers_change_only_fair_value(self) -> None:
        rnd = prepared_round(5, raw=100.0, category="labor")
        table = {"__global__": 2.0, "labor": 3.0}

        lines = ce.line_evaluations(rnd, table)

        self.assertEqual(lines[0].raw_estimate, 100.0)
        self.assertEqual(lines[0].global_estimate, 200.0)
        self.assertEqual(lines[0].hierarchical_estimate, 300.0)
        self.assertEqual(ce.policy_for(rnd, lines, "RAW")[1], (90.0, 100.0))
        self.assertEqual(ce.policy_for(rnd, lines, "GLOBAL")[1], (180.0, 200.0))
        self.assertEqual(
            ce.policy_for(rnd, lines, "HIERARCHICAL")[1], (270.0, 300.0)
        )

    def test_uncovered_line_keeps_the_same_floor_for_every_strategy(self) -> None:
        rnd = prepared_round(5, raw=100.0, category="labor", covered=False)
        lines = ce.line_evaluations(
            rnd, {"__global__": 2.0, "labor": 3.0}
        )

        for strategy in ce.STRATEGIES:
            self.assertEqual(
                ce.policy_for(rnd, lines, strategy)[1],
                (ce.MIN_CHARGE, 0.0),
            )


if __name__ == "__main__":
    unittest.main()
