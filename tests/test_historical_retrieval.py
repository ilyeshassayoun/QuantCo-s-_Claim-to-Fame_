from __future__ import annotations

import unittest

from historical_retrieval import Comparable, rank_matches, tokens
from invoice_lines import InvoiceLine


class HistoricalRetrievalTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
