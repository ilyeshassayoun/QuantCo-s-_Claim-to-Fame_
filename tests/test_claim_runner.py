from __future__ import annotations

import unittest
from pathlib import Path

from claim_runner import (
    CaseAnalysis,
    LineDecision,
    invoice_indices,
    payload_for,
    validate_payload,
    visual_context,
)


ROOT = Path(__file__).resolve().parents[1]


class InvoiceParsingTests(unittest.TestCase):
    def test_quantity_is_not_mistaken_for_an_index(self) -> None:
        # Game 17 contains a quantity of 25 m² but only POS 1 through 20.
        self.assertEqual(invoice_indices(ROOT / "cases" / "case_17"), list(range(1, 21)))

    def test_non_contiguous_printed_indices_are_preserved(self) -> None:
        expected = list(range(1, 12)) + list(range(13, 24))
        self.assertEqual(invoice_indices(ROOT / "cases" / "case_11"), expected)


class PayloadTests(unittest.TestCase):
    def test_related_upgrade_preserves_positive_like_for_like_baseline(self) -> None:
        line = LineDecision(
            index=1,
            coverage="excluded",
            related=True,
            estimated_fair_gross=1300,
            conservative_fair_gross=1050,
            confidence=0.7,
            charge_price=0,
            acceptance_limit=0,
        )

        self.assertEqual(line.coverage, "uncertain")
        self.assertEqual(line.estimated_fair_gross, 1300)

    def test_missing_lines_are_filled_and_invented_lines_are_dropped(self) -> None:
        analysis = CaseAnalysis(lines=[
            LineDecision(
                index=1,
                coverage="covered",
                related=True,
                estimated_fair_gross=100,
                conservative_fair_gross=80,
                confidence=0.8,
                charge_price=90,
                acceptance_limit=100,
            ),
            LineDecision(
                index=99,
                coverage="excluded",
                related=False,
                estimated_fair_gross=0,
                conservative_fair_gross=0,
                confidence=0.8,
                charge_price=0,
                acceptance_limit=0,
            ),
        ])

        payload = payload_for(analysis, [1, 2])

        self.assertEqual([item["index"] for item in payload], [1, 2])
        self.assertEqual(payload[1], {"index": 2, "charge_price": 0.0, "acceptance_limit": 0.0})
        validate_payload(payload, [1, 2])

    def test_validation_rejects_an_invented_index(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "index mismatch"):
            validate_payload(
                [{"index": 1, "charge_price": 1.0, "acceptance_limit": 1.0}],
                [2],
            )


class VisualContextTests(unittest.TestCase):
    def test_damage_photo_prevents_redundant_invoice_renders(self) -> None:
        # The case has one photo and a four-page invoice. Photo-first selection
        # should return only the photo rather than filling all four image slots.
        self.assertEqual(len(visual_context(ROOT / "cases" / "case_17")), 1)


if __name__ == "__main__":
    unittest.main()
