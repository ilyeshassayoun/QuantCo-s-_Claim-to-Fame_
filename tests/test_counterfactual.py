from __future__ import annotations

import unittest

import counterfactual as cf
import field_analysis as fa


class CapTests(unittest.TestCase):
    def test_cap_has_an_absolute_floor(self) -> None:
        # Nine teams settled at exactly 2000.00 on game 22 line 1, whose
        # threshold is below 246, so 4t cannot be what bound them.
        self.assertEqual(cf.cap_for(100.0), 2000.0)

    def test_cap_is_four_times_the_threshold_once_that_exceeds_the_floor(self) -> None:
        # Game 19 line 4 settled four separate teams at exactly 3848.48.
        self.assertEqual(cf.cap_for(962.12), 3848.48)

    def test_a_charge_above_the_cap_is_always_fraudulent(self) -> None:
        # cap >= 4t > t, so rejecting anything above the cap is never wrongful.
        for t in (0.0, 10.0, 500.0, 7225.0):
            self.assertGreater(cf.cap_for(t), t)


class LinePayoffTests(unittest.TestCase):
    def test_a_fair_charge_is_paid_by_every_reviewer(self) -> None:
        income, _ = cf.line_payoff(
            a=80.0, b=0.0, t=100.0,
            opp_charges={"x": 0.0, "y": 0.0}, opp_limits={"x": 0.0, "y": 0.0},
        )

        self.assertEqual(income, 160.0)

    def test_a_fraudulent_charge_only_earns_from_reviewers_that_accept(self) -> None:
        income, _ = cf.line_payoff(
            a=150.0, b=0.0, t=100.0,
            opp_charges={"x": 0.0, "y": 0.0},
            opp_limits={"x": 200.0, "y": 100.0},
        )

        self.assertEqual(income, 150.0)

    def test_accepted_fraud_settles_at_the_cap(self) -> None:
        _, cost = cf.line_payoff(
            a=0.0, b=10_000.0, t=100.0,
            opp_charges={"x": 9_000.0}, opp_limits={},
        )

        self.assertEqual(cost, 2000.0)

    def test_wrongly_rejecting_a_fair_charge_costs_one_and_a_half(self) -> None:
        _, cost = cf.line_payoff(
            a=0.0, b=50.0, t=100.0,
            opp_charges={"x": 80.0}, opp_limits={},
        )

        self.assertEqual(cost, 120.0)

    def test_rightly_rejecting_fraud_is_free(self) -> None:
        _, cost = cf.line_payoff(
            a=0.0, b=50.0, t=100.0,
            opp_charges={"x": 900.0}, opp_limits={},
        )

        self.assertEqual(cost, 0.0)

    def test_a_zero_charge_is_dominated_by_the_floor_charge(self) -> None:
        """The change deployed to production: charging cannot lose points."""
        for t in (0.0, 25.0, 400.0):
            zero, _ = cf.line_payoff(0.0, 0.0, t, {"x": 0.0}, {"x": 0.0})
            floor, _ = cf.line_payoff(50.0, 0.0, t, {"x": 0.0}, {"x": 5.0})
            self.assertEqual(zero, 0.0)
            self.assertGreaterEqual(floor, zero)


class ReconstructionTests(unittest.TestCase):
    ROWS = [
        # "high" charged 400 and was rejected without payment: 400 > t.
        {"issuer": "high", "reviewer": "a", "line_item_index": 1, "accepted": False, "amount": 0.0},
        {"issuer": "high", "reviewer": "b", "line_item_index": 1, "accepted": True, "amount": 400.0},
        # "low" charged 100 and was paid even by the reviewer that rejected: 100 <= t.
        {"issuer": "low", "reviewer": "a", "line_item_index": 1, "accepted": False, "amount": 100.0},
        {"issuer": "low", "reviewer": "b", "line_item_index": 1, "accepted": True, "amount": 100.0},
    ]

    def facts(self):
        return fa.line_facts(1, ["high", "low", "a", "b"], self.ROWS)[1]

    def test_a_rejection_that_still_paid_is_a_lower_bound(self) -> None:
        self.assertEqual(self.facts().t_lo, 100.0)

    def test_a_rejection_that_paid_nothing_is_an_upper_bound(self) -> None:
        self.assertEqual(self.facts().t_hi, 400.0)

    def test_limits_are_bracketed_not_pinned(self) -> None:
        f = self.facts()
        # "a" rejected both charges, so its limit is below the smaller of them.
        self.assertEqual(fa.limit_bracket(f, "a"), (0.0, 100.0))
        # "b" accepted both, so its limit is at least the larger.
        self.assertEqual(fa.limit_bracket(f, "b"), (400.0, fa.INF))

    def test_settled_scores_apply_the_penalty_only_to_wrongful_rejections(self) -> None:
        scores = fa.team_scores(self.ROWS)

        self.assertEqual(scores["high"], 400.0)
        self.assertEqual(scores["low"], 200.0)
        self.assertEqual(scores["a"], -150.0)   # 1.5 x 100 wrongful rejection
        self.assertEqual(scores["b"], -500.0)   # 400 fraud accepted + 100 fair


if __name__ == "__main__":
    unittest.main()
