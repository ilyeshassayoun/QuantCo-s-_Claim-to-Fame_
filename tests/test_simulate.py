from __future__ import annotations

import unittest

from simulate import payoff, payoff_by_line, settled_score_by_line


class PayoffTests(unittest.TestCase):
    def test_accepted_fraud_is_limited_by_the_secret_line_cap(self) -> None:
        # Our EUR 500 fraud charge is accepted but settles at the EUR 400 cap.
        # Their EUR 300 fraud charge is below the same cap and transfers in full.
        lines = {1: (500.0, 350.0)}
        charges = {("opponent", 1): 300.0}
        limits = {("opponent", 1): 600.0}

        self.assertEqual(
            payoff(lines, charges, limits, {1: 100.0}, ["opponent"], caps={1: 400.0}),
            100.0,
        )

    def test_wrongful_rejection_of_fair_work_costs_one_and_a_half(self) -> None:
        lines = {1: (0.0, 50.0)}
        charges = {("opponent", 1): 80.0}

        self.assertEqual(
            payoff(lines, charges, {}, {1: 100.0}, ["opponent"]),
            -120.0,
        )

    def test_line_components_sum_to_total_payoff(self) -> None:
        lines = {1: (90.0, 100.0), 2: (500.0, 350.0)}
        charges = {("opponent", 1): 80.0, ("opponent", 2): 300.0}
        limits = {("opponent", 1): 100.0, ("opponent", 2): 600.0}
        thresholds = {1: 100.0, 2: 100.0}

        components = payoff_by_line(lines, charges, limits, thresholds, ["opponent"])

        self.assertEqual(sum(components.values()), payoff(lines, charges, limits, thresholds, ["opponent"]))

    def test_settled_rows_include_wrongful_rejection_penalty(self) -> None:
        rows = [
            {"issuer": "us", "reviewer": "them", "line_item_index": 1,
             "accepted": True, "amount": 100.0},
            {"issuer": "them", "reviewer": "us", "line_item_index": 1,
             "accepted": False, "amount": 80.0},
        ]

        self.assertEqual(settled_score_by_line(rows, team="us"), {1: -20.0})


if __name__ == "__main__":
    unittest.main()
