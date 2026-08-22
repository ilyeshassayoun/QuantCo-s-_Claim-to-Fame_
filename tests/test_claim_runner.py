from __future__ import annotations

import unittest
from pathlib import Path

from claim_runner import (
    CaseAnalysis,
    LineDecision,
    MIN_CHARGE,
    coverage_review_candidates,
    invoice_indices,
    merge_coverage_review,
    payload_for,
    price_lines,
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
    @staticmethod
    def line(
        index: int,
        *,
        coverage: str = "covered",
        related: bool = True,
        estimate: float = 100,
        conservative: float = 80,
        confidence: float = 0.8,
    ) -> LineDecision:
        return LineDecision(
            index=index,
            coverage=coverage,
            related=related,
            estimated_fair_gross=estimate,
            conservative_fair_gross=conservative,
            confidence=confidence,
            charge_price=0,
            acceptance_limit=0,
        )

    def test_conservative_estimate_cannot_exceed_central_estimate(self) -> None:
        line = LineDecision(
            index=1,
            coverage="covered",
            related=True,
            estimated_fair_gross=100,
            conservative_fair_gross=140,
            confidence=0.5,
            charge_price=0,
            acceptance_limit=0,
        )

        self.assertEqual(line.conservative_fair_gross, 100)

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
        # A line the model never returned still charges the floor: a charge that
        # is too high is rejected at no cost, so omitting one only forfeits income.
        self.assertEqual(
            payload[1],
            {"index": 2, "charge_price": MIN_CHARGE, "acceptance_limit": 0.0},
        )
        validate_payload(payload, [1, 2])

    def test_validation_rejects_an_invented_index(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "index mismatch"):
            validate_payload(
                [{"index": 1, "charge_price": 1.0, "acceptance_limit": 1.0}],
                [2],
            )

    def test_coverage_review_targets_only_low_confidence_zero_lines(self) -> None:
        analysis = CaseAnalysis(lines=[
            self.line(1, coverage="excluded", related=False, estimate=0, conservative=0, confidence=0.1),
            self.line(2, coverage="excluded", related=False, estimate=0, conservative=0, confidence=0.9),
            self.line(3, confidence=0.1),
        ])

        self.assertEqual([line.index for line in coverage_review_candidates(analysis)], [1])

    def test_coverage_review_only_merges_high_confidence_positive_rescue(self) -> None:
        preliminary = CaseAnalysis(lines=[
            self.line(1, coverage="excluded", related=False, estimate=0, conservative=0, confidence=0.1),
            self.line(2, coverage="excluded", related=False, estimate=0, conservative=0, confidence=0.1),
            self.line(3, estimate=200, conservative=180, confidence=0.9),
        ])
        review = CaseAnalysis(lines=[
            self.line(1, estimate=150, conservative=120, confidence=0.9),
            # Below REVIEW_RESCUE_CONFIDENCE, which admits exactly 0.60.
            self.line(2, estimate=300, conservative=250, confidence=0.55),
        ])

        merged, rescued = merge_coverage_review(preliminary, review, {1, 2})

        self.assertEqual(rescued, [1])
        self.assertEqual(merged.lines[0].charge_price, 135)
        self.assertEqual(merged.lines[0].acceptance_limit, 150)
        # Not rescued, so it keeps the floor charge and accepts nothing.
        self.assertEqual(merged.lines[1].charge_price, MIN_CHARGE)
        self.assertEqual(merged.lines[1].acceptance_limit, 0)
        self.assertEqual(merged.lines[2].estimated_fair_gross, 200)


class VisualContextTests(unittest.TestCase):
    def test_damage_photo_prevents_redundant_invoice_renders(self) -> None:
        # The case has one photo and a four-page invoice. Photo-first selection
        # should return only the photo rather than filling all four image slots.
        self.assertEqual(len(visual_context(ROOT / "cases" / "case_17")), 1)


class FloorChargeTests(unittest.TestCase):
    """A zero charge is strictly dominated, so excluded lines still charge a floor."""

    @staticmethod
    def analysis(**kwargs) -> CaseAnalysis:
        defaults = dict(
            index=1,
            coverage="excluded",
            related=False,
            estimated_fair_gross=0,
            conservative_fair_gross=0,
            confidence=0.8,
            charge_price=0,
            acceptance_limit=0,
        )
        defaults.update(kwargs)
        return CaseAnalysis(lines=[LineDecision(**defaults)])

    def test_excluded_line_charges_the_floor_and_accepts_nothing(self) -> None:
        analysis = self.analysis()

        price_lines(analysis)

        self.assertEqual(analysis.lines[0].charge_price, MIN_CHARGE)
        self.assertEqual(analysis.lines[0].acceptance_limit, 0.0)

    def test_unrelated_line_charges_the_floor(self) -> None:
        analysis = self.analysis(coverage="covered", related=False, estimated_fair_gross=900)

        price_lines(analysis)

        self.assertEqual(analysis.lines[0].charge_price, MIN_CHARGE)
        self.assertEqual(analysis.lines[0].acceptance_limit, 0.0)

    def test_covered_line_is_untouched_by_the_floor(self) -> None:
        analysis = self.analysis(coverage="covered", related=True,
                                 estimated_fair_gross=200, conservative_fair_gross=150)

        price_lines(analysis)

        self.assertEqual(analysis.lines[0].charge_price, 180.0)
        self.assertEqual(analysis.lines[0].acceptance_limit, 200.0)

    def test_a_small_covered_estimate_is_not_raised_to_the_floor(self) -> None:
        # Flooring a genuinely fair small charge would trade a guaranteed
        # 16x payment for a lottery, so the floor applies only to zero lines.
        analysis = self.analysis(coverage="covered", related=True,
                                 estimated_fair_gross=20, conservative_fair_gross=15)

        price_lines(analysis)

        self.assertEqual(analysis.lines[0].charge_price, 18.0)

    def test_floor_charge_does_not_hide_a_low_confidence_zero_from_review(self) -> None:
        analysis = self.analysis(confidence=0.1)

        price_lines(analysis)

        self.assertEqual([line.index for line in coverage_review_candidates(analysis)], [1])


class InsurancePayloadTests(unittest.TestCase):
    """The model-free payload that guarantees a round is never lost outright."""

    def test_insurance_payload_is_never_worse_than_submitting_nothing(self) -> None:
        printed = [1, 2, 5]
        insurance = [
            {"index": index, "charge_price": MIN_CHARGE, "acceptance_limit": 0.0}
            for index in printed
        ]

        validate_payload(insurance, printed)
        # Not submitting leaves every limit at zero anyway, so the limits match
        # and the charges can only add income.
        self.assertTrue(all(item["acceptance_limit"] == 0.0 for item in insurance))
        self.assertTrue(all(item["charge_price"] > 0 for item in insurance))
        self.assertEqual([item["index"] for item in insurance], printed)


if __name__ == "__main__":
    unittest.main()
