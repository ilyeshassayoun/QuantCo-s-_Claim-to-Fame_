from __future__ import annotations

import unittest

from historical_retrieval import Comparable, case_similarities, rank_matches, tokens
from invoice_lines import InvoiceLine, decompose_scope, has_betterment, ordinary_baseline_text


class HistoricalRetrievalTests(unittest.TestCase):
    def test_composite_scope_is_exposed_without_creating_invoice_lines(self) -> None:
        parts = decompose_scope(
            "Leak detection and moisture measurement including technician call-out"
        )

        self.assertGreaterEqual(len(parts), 3)
        self.assertIn("Leak detection", parts)

    def test_betterment_keeps_the_ordinary_replacement_for_retrieval(self) -> None:
        text = "Replace damaged table with premium designer table"

        self.assertTrue(has_betterment(text))
        self.assertNotIn("premium", tokens(ordinary_baseline_text(text)))
        self.assertIn("table", tokens(ordinary_baseline_text(text)))

    def test_synonyms_normalize_equivalent_trade_wording(self) -> None:
        self.assertIn("transport", tokens("Vehicle costs"))
        self.assertIn("transport", tokens("Travel journey"))
        self.assertIn("dry", tokens("Construction dryer and drying"))

    def test_compatible_exact_comparable_outranks_generic_line(self) -> None:
        current = InvoiceLine(1, "Vehicle costs", 1, "pcs")
        exact = Comparable(20, 3, "Vehicle costs", 1, "pcs", "fees_admin", 80, 100)
        generic = Comparable(21, 4, "Vehicle and specialist labour", 8, "hrs", "fees_admin", 500, 700)

        ranked = rank_matches(current, [generic, exact])

        self.assertEqual(ranked[0][1], exact)

    def test_unrelated_line_is_not_retrieved_on_category_alone(self) -> None:
        current = InvoiceLine(1, "Replace boiler and flue", 1, "flat rate")
        unrelated = Comparable(20, 3, "Repair damaged bicycle", 1, "flat rate", "repair_trade", 80, 100)

        self.assertEqual(rank_matches(current, [unrelated]), [])

    def test_shared_generic_repair_word_is_not_enough(self) -> None:
        current = InvoiceLine(1, "Wall preparation and rough repair in basement", 1, "flat rate")
        unrelated = Comparable(
            20, 3, "Locate and repair separated pool supply connection", 1,
            "flat rate", "repair_trade", 40, 80,
        )

        self.assertEqual(rank_matches(current, [unrelated]), [])

    def test_whole_case_similarity_breaks_an_exact_line_tie(self) -> None:
        current = InvoiceLine(1, "Vehicle costs", 1, "pcs")
        old_case = Comparable(5, 4, "Vehicle costs", 1, "pcs", "fees_admin", 20, 40)
        recent_isolated = Comparable(28, 2, "Vehicle costs", 1, "pcs", "fees_admin", 0, 25)

        ranked = rank_matches(current, [recent_isolated, old_case], case_scores={5: 0.9, 28: 0.1})

        self.assertEqual(ranked[0][1], old_case)

    def test_repeated_invoice_has_high_case_similarity(self) -> None:
        current = {
            1: InvoiceLine(1, "Leak detection call-out", 1, "pcs"),
            2: InvoiceLine(2, "Vehicle costs", 1, "pcs"),
        }
        history = [
            Comparable(5, 1, "Leak detection call-out", 1, "pcs", "drying", 300, 500),
            Comparable(5, 2, "Vehicle costs", 1, "pcs", "fees_admin", 20, 40),
            Comparable(8, 2, "Vehicle costs", 1, "pcs", "fees_admin", 20, 40),
        ]

        scores = case_similarities(current, history)

        self.assertGreater(scores[5], scores[8])


if __name__ == "__main__":
    unittest.main()
