from __future__ import annotations

import math
import unittest

import line_index as li
import opponent_model as om
import optimizer as opt
import threshold_model as tm


def indexed(game, index, description, unit, quantity, t_low, t_high, estimate=100.0):
    return li.IndexedLine(
        game=game, index=index, description=description,
        category=li.C.classify(description), unit=unit, quantity=quantity,
        quantity_basis=li.C.quantity_kind(unit), estimate=estimate,
        t_low=t_low, t_high=t_high, tokens=tuple(li.tokens(description)),
    )


class RetrievalTests(unittest.TestCase):
    CORPUS = [
        indexed(1, 1, "Large-area structural drying of the cellar", "m²", 40, 800, 900),
        indexed(2, 1, "Contractor administration fee", "flat rate", 1, 0, 20),
        indexed(3, 1, "Replace laptop screen after impact", "pcs", 1, 100, 170),
    ]

    def test_the_nearest_comparable_line_ranks_first(self) -> None:
        index = li.Index(self.CORPUS)

        result = index.query("Structural drying of cellar walls", unit="m²")

        self.assertEqual(result.neighbours[0][1].index, 1)
        self.assertEqual(result.neighbours[0][1].game, 1)

    def test_an_incompatible_quantity_basis_is_demoted(self) -> None:
        index = li.Index(self.CORPUS)
        per_area = index.query("structural drying", unit="m²")
        flat = index.query("structural drying", unit="flat rate")

        self.assertGreater(per_area.similarity, flat.similarity)

    def test_unmatched_text_returns_nothing_to_price_from(self) -> None:
        index = li.Index(self.CORPUS)

        result = index.query("helicopter charter to offshore platform", unit="pcs")

        self.assertEqual(result.sample_size, 0)
        self.assertIsNone(result.rate_quantiles())

    def test_measured_lines_report_a_per_unit_rate(self) -> None:
        # 40 m2 with a threshold bracket of (800, 900) is roughly 21 per m2.
        line = self.CORPUS[0]
        self.assertAlmostEqual(line.rate_low, 20.0)
        self.assertAlmostEqual(line.rate_high, 22.5)


class CensoredLikelihoodTests(unittest.TestCase):
    def test_a_one_sided_interval_still_contributes(self) -> None:
        """The whole point of the censored likelihood: open brackets count."""
        open_above = tm.Observation(1, 1, "labor", 100.0, 80.0, tm.INF)

        value = tm._interval_loglik(open_above, a0=0.0, a1=1.0, sigma=1.0)

        self.assertTrue(math.isfinite(value))
        self.assertLess(value, 0.0)

    def test_an_interval_around_the_mode_is_likelier_than_one_in_the_tail(self) -> None:
        near = tm.Observation(1, 1, "labor", 100.0, 90.0, 110.0)
        far = tm.Observation(1, 2, "labor", 100.0, 9000.0, 11000.0)

        self.assertGreater(
            tm._interval_loglik(near, 0.0, 1.0, 1.0),
            tm._interval_loglik(far, 0.0, 1.0, 1.0),
        )

    def test_fit_recovers_a_known_relationship(self) -> None:
        # Thresholds generated at exactly half the estimate, tightly bracketed.
        observations = [
            tm.Observation(1, i, "labor", estimate, 0.49 * estimate, 0.51 * estimate)
            for i, estimate in enumerate([50, 80, 120, 200, 350, 500, 800, 1200,
                                          1800, 2500, 60, 90, 150, 260, 400, 700])
        ]

        model = tm.fit(observations)

        for estimate in (100.0, 1000.0):
            self.assertAlmostEqual(
                model.quantile(estimate, "labor", 0.5) / estimate, 0.5, delta=0.12
            )

    def test_too_little_evidence_falls_back_to_the_estimate(self) -> None:
        model = tm.fit([tm.Observation(1, 1, "labor", 100.0, 50.0, 150.0)])

        self.assertEqual((model.a0, model.a1), (0.0, 1.0))

    def test_probit_and_phi_invert_each_other(self) -> None:
        for p in (0.05, 0.25, 0.5, 0.75, 0.95):
            self.assertAlmostEqual(tm._phi(tm._probit(p)), p, places=4)


class AcceptanceCurveTests(unittest.TestCase):
    def test_the_curve_never_increases_with_the_charge(self) -> None:
        points = [(0.1, 1.0), (0.2, 0.0), (0.3, 1.0), (0.4, 1.0), (0.5, 0.0), (0.6, 0.0)]
        xs, ps = om._pava(points)

        self.assertEqual(len(xs), len(ps))
        for earlier, later in zip(ps, ps[1:]):
            self.assertGreaterEqual(earlier + 1e-9, later)

    def test_an_empty_curve_falls_back_to_the_field_rate(self) -> None:
        self.assertAlmostEqual(om.AcceptanceCurve().probability(1.0), 0.25)


class OptimizerTests(unittest.TestCase):
    class FlatModel:
        """A threshold known to be exactly the estimate."""

        def samples(self, estimate, category, count=41):
            return [estimate] * count

        def p_at_least(self, estimate, category, x):
            return 1.0 if x <= estimate else 0.0

    def test_a_known_threshold_is_charged_in_full(self) -> None:
        charge, _ = opt.best_charge(100.0, self.FlatModel(), None, None, "labor")

        self.assertAlmostEqual(charge, 100.0, delta=0.01)

    def test_a_known_threshold_is_also_the_right_limit(self) -> None:
        limit = opt.best_limit(100.0, self.FlatModel(), None, "labor")

        self.assertAlmostEqual(limit, 100.0, delta=5.0)

    def test_the_limit_obeys_the_two_thirds_rule(self) -> None:
        # Accepting is worth it only while P(fair) exceeds 2/3, because a wrongly
        # rejected fair charge costs 0.5x while accepted fraud costs the full x.
        samples = [1000.0] * 41
        self.assertTrue(opt._accepting_is_cheaper(100.0, 0.70, samples))
        self.assertFalse(opt._accepting_is_cheaper(100.0, 0.60, samples))

    def test_a_zero_estimate_still_charges_the_floor(self) -> None:
        decision = opt.decide(0.0, "other", self.FlatModel(), None)

        self.assertEqual(decision.charge, opt.MIN_CHARGE)
        self.assertEqual(decision.limit, 0.0)


if __name__ == "__main__":
    unittest.main()
