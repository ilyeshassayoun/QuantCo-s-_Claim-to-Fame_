from __future__ import annotations

import unittest

import evaluate


class PromotionGateTests(unittest.TestCase):
    @staticmethod
    def healthy() -> dict:
        return {
            "delta_total": 100.0,
            "delta_ex_best": 20.0,
            "delta_worst": 5.0,
            "delta_cvar10": 3.0,
            "pessimistic_delta": 1.0,
        }

    def test_a_candidate_that_improves_profit_and_tail_passes(self) -> None:
        self.assertTrue(evaluate.passes_promotion_gate(self.healthy()))

    def test_average_profit_cannot_hide_a_worse_lower_tail(self) -> None:
        summary = self.healthy()
        summary["delta_cvar10"] = -0.01

        self.assertFalse(evaluate.passes_promotion_gate(summary))

    def test_average_profit_cannot_hide_a_worse_pessimistic_scenario(self) -> None:
        summary = self.healthy()
        summary["pessimistic_delta"] = -0.01

        self.assertFalse(evaluate.passes_promotion_gate(summary))


if __name__ == "__main__":
    unittest.main()
