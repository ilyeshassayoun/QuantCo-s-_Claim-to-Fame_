from __future__ import annotations

import unittest

from simulate import payoff, payoff_by_line


class PayoffTests(unittest.TestCase):
    def test_accepted_fraud_is_paid_in_full_without_a_threshold_cap(self) -> None:
        # Our EUR 500 fraud charge is accepted by the opponent.  Their EUR 300
        # fraud charge is accepted by us.  Both transfer in full even though the
        # hidden threshold is only EUR 100, leaving us EUR 200 net.
        lines = {1: (500.0, 350.0)}
        charges = {("opponent", 1): 300.0}
        limits = {("opponent", 1): 600.0}

        self.assertEqual(
            payoff(lines, charges, limits, {1: 100.0}, ["opponent"]),
            200.0,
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


if __name__ == "__main__":
    unittest.main()
