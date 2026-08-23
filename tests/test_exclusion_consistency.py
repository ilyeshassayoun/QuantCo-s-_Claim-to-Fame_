from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import claim_runner
import historical_retrieval
import invoice_lines
import synthetic_benchmark as sb
from claim_runner import (
    CHARGE_FRACTION,
    CaseAnalysis,
    CoverageReviewAnalysis,
    CoverageReviewDecision,
    LIMIT_FRACTION,
    LineDecision,
    MIN_CHARGE,
    coverage_review_candidates,
    exclusion_review_plan,
    merge_coverage_review,
    payload_for,
    review_low_confidence_zeros,
)
from invoice_lines import InvoiceLine


ROOT = Path(__file__).resolve().parents[1]


def decision(
    index: int,
    *,
    coverage: str = "excluded",
    related: bool = False,
    estimate: float = 0.0,
    conservative: float = 0.0,
    confidence: float = 0.90,
) -> LineDecision:
    return LineDecision(
        index=index,
        coverage=coverage,
        related=related,
        estimated_fair_gross=estimate,
        conservative_fair_gross=conservative,
        confidence=confidence,
        charge_price=0.0,
        acceptance_limit=0.0,
    )


class ExclusionReviewPlanTests(unittest.TestCase):
    def test_game_15_flags_the_high_confidence_quantity_inconsistency(self) -> None:
        analysis = CaseAnalysis.model_validate_json(
            (ROOT / "ledger" / "game_15_analysis.json").read_text()
        )

        plan = exclusion_review_plan(analysis, 15, ROOT / "cases" / "case_15")
        by_index = {candidate.line.index: candidate for candidate in plan}

        # Both decisions were made at high confidence. Line 8 prices 0.75 hours
        # of this exact scope, while line 9 excludes six hours of the same work.
        self.assertIn(9, by_index)
        self.assertEqual(by_index[9].line.confidence, 0.90)
        self.assertIn(8, by_index[9].similar_covered_indices)
        reasons = " ".join(by_index[9].reasons)
        self.assertIn("highly similar", reasons)
        self.assertIn("substantial measured_time quantity", reasons)
        self.assertIn("same disposal category", reasons)
        self.assertIn("nearby covered line", reasons)

        # The separate garden-furniture inspection is explicitly outside the
        # described cellar loss and must not displace the real inconsistency.
        self.assertNotIn(29, by_index)

    def test_strong_explicit_exclusions_are_suppressed(self) -> None:
        analysis = CaseAnalysis(lines=[
            decision(
                1,
                coverage="covered",
                related=True,
                estimate=45.0,
                conservative=40.0,
                confidence=0.85,
            ),
            decision(2),
            decision(3),
            decision(4),
            decision(5),
        ])
        parsed = {
            1: InvoiceLine(1, "Removal and disposal of damaged insulation", 0.75, "hrs"),
            2: InvoiceLine(2, "Removal and disposal of damaged insulation", 6.0, "hrs"),
            3: InvoiceLine(
                3,
                "Duplicate removal and disposal of damaged insulation, already included in line 1",
                20.0,
                "hrs",
            ),
            4: InvoiceLine(
                4,
                "Pre-existing insulation work expressly excluded by the policy",
                20.0,
                "hrs",
            ),
            5: InvoiceLine(
                5,
                "Unrelated inspection outside the insured loss",
                20.0,
                "hrs",
            ),
        }
        # Give every excluded line a strong retrieval signal. The explicit
        # exclusion veto must therefore be what suppresses lines 3-5.
        implied = {index: 10_000.0 for index in (2, 3, 4, 5)}

        with (
            patch.object(invoice_lines, "parse", return_value=parsed),
            patch.object(historical_retrieval, "price_from_history", return_value=implied),
        ):
            plan = exclusion_review_plan(analysis, 99, ROOT / "cases" / "unused")

        self.assertEqual([candidate.line.index for candidate in plan], [2])
        self.assertIn(1, plan[0].similar_covered_indices)

    def test_plan_is_capped_at_four_and_order_is_stable(self) -> None:
        # Deliberately scramble the analysis order. Equal-priority lines 1 and 2
        # must use the stable line-index tie break, and only four may be reviewed.
        analysis = CaseAnalysis(lines=[decision(index) for index in (6, 2, 5, 1, 4, 3)])
        parsed = {
            index: InvoiceLine(index, f"Ordinary repair task {index}", 1.0, "hrs")
            for index in range(1, 7)
        }
        implied = {1: 900.0, 2: 900.0, 3: 800.0, 4: 700.0, 5: 600.0, 6: 500.0}

        with (
            patch.object(invoice_lines, "parse", return_value=parsed),
            patch.object(historical_retrieval, "price_from_history", return_value=implied),
        ):
            first = exclusion_review_plan(analysis, 99, ROOT / "cases" / "unused")
            second = exclusion_review_plan(analysis, 99, ROOT / "cases" / "unused")
            wrapped = coverage_review_candidates(analysis, 99, ROOT / "cases" / "unused")

        first_indices = [candidate.line.index for candidate in first]
        self.assertEqual(first_indices, [1, 2, 3, 4])
        self.assertEqual(
            first_indices,
            [candidate.line.index for candidate in second],
        )
        self.assertEqual(first_indices, [line.index for line in wrapped])
        self.assertTrue(all(
            left.priority_score >= right.priority_score
            for left, right in zip(first, first[1:])
        ))

    def test_low_confidence_rule_is_preserved_but_explicit_scope_is_protected(self) -> None:
        analysis = CaseAnalysis(lines=[decision(1, confidence=0.10)])
        parsed = {
            1: InvoiceLine(1, "Optional catering for an unrelated work crew", 8.0, "pcs")
        }

        with (
            patch.object(invoice_lines, "parse", return_value=parsed),
            patch.object(historical_retrieval, "price_from_history", return_value={}),
        ):
            plan = exclusion_review_plan(analysis, 99, ROOT / "cases" / "unused")

        self.assertEqual([candidate.line.index for candidate in plan], [1])
        self.assertIn("low-confidence-zero", " ".join(plan[0].reasons))
        self.assertIsNotNone(plan[0].protected_reason)

        proposed_rescue = CaseAnalysis(lines=[decision(
            1,
            coverage="covered",
            related=True,
            estimate=500.0,
            conservative=400.0,
            confidence=0.95,
        )])
        merged, rescued = merge_coverage_review(
            analysis,
            proposed_rescue,
            {1},
            protected_indices={1},
        )
        self.assertEqual(rescued, [])
        self.assertEqual(merged.lines[0].coverage, "excluded")

    def test_absence_of_exclusion_wording_is_not_enough_by_itself(self) -> None:
        analysis = CaseAnalysis(lines=[decision(1)])
        parsed = {
            1: InvoiceLine(1, "Bespoke commemorative plaque", 1.0, "flat")
        }

        with (
            patch.object(invoice_lines, "parse", return_value=parsed),
            patch.object(historical_retrieval, "price_from_history", return_value={}),
        ):
            plan = exclusion_review_plan(analysis, 99, ROOT / "cases" / "unused")

        self.assertEqual(plan, [])

    def test_explicit_policy_exclusion_protects_source_component(self) -> None:
        archive = ROOT / "synthetic_cases" / "zips" / "S001_ensuing-water-damage.zip"
        analysis = CaseAnalysis(lines=[
            decision(1, related=True),
            decision(
                2,
                coverage="covered",
                related=True,
                estimate=420.0,
                conservative=320.0,
                confidence=0.80,
            ),
            decision(
                3,
                coverage="covered",
                related=True,
                estimate=1150.0,
                conservative=900.0,
                confidence=0.80,
            ),
        ])
        proposed_rescue = CaseAnalysis(lines=[decision(
            1,
            coverage="uncertain",
            related=True,
            estimate=250.0,
            conservative=200.0,
            confidence=0.95,
        )])

        with tempfile.TemporaryDirectory() as tmp:
            case_dir = sb.extract_archive(archive, Path(tmp))
            with patch.object(
                historical_retrieval, "price_from_history", return_value={}
            ):
                plan = exclusion_review_plan(analysis, 99, case_dir)

            self.assertNotIn(1, [candidate.line.index for candidate in plan])
            merged, rescued = merge_coverage_review(
                analysis,
                proposed_rescue,
                {1},
                case_dir=case_dir,
            )

        self.assertEqual(rescued, [])
        self.assertEqual(merged.lines[0].coverage, "excluded")


class ExclusionReviewMergeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.preliminary = CaseAnalysis(lines=[decision(1)])

    def test_uncertain_related_positive_review_at_gate_is_rescued(self) -> None:
        review = CaseAnalysis(lines=[decision(
            1,
            coverage="uncertain",
            related=True,
            estimate=300.0,
            conservative=250.0,
            confidence=0.60,
        )])

        merged, rescued = merge_coverage_review(self.preliminary, review, {1})

        self.assertEqual(rescued, [1])
        self.assertEqual(merged.lines[0].coverage, "uncertain")
        self.assertTrue(merged.lines[0].related)
        self.assertGreater(merged.lines[0].charge_price, 0.0)
        self.assertGreater(merged.lines[0].acceptance_limit, 0.0)

    def test_unsafe_reviews_are_rejected(self) -> None:
        unsafe = {
            "below the medium-band floor": decision(
                1,
                coverage="uncertain",
                related=True,
                estimate=300.0,
                conservative=250.0,
                confidence=0.399,
            ),
            "in the medium band with no retrieval support": decision(
                1,
                coverage="uncertain",
                related=True,
                estimate=300.0,
                conservative=250.0,
                confidence=0.50,
            ),
            "unrelated": decision(
                1,
                coverage="uncertain",
                related=False,
                estimate=300.0,
                conservative=250.0,
                confidence=0.90,
            ),
            "still excluded": decision(
                1,
                coverage="excluded",
                related=False,
                estimate=300.0,
                conservative=250.0,
                confidence=0.90,
            ),
            "zero central": decision(
                1,
                coverage="uncertain",
                related=True,
                estimate=0.0,
                conservative=0.0,
                confidence=0.90,
            ),
            "zero conservative": decision(
                1,
                coverage="uncertain",
                related=True,
                estimate=300.0,
                conservative=0.0,
                confidence=0.90,
            ),
        }

        for label, line in unsafe.items():
            with self.subTest(label=label):
                merged, rescued = merge_coverage_review(
                    self.preliminary,
                    CaseAnalysis(lines=[line]),
                    {1},
                )
                self.assertEqual(rescued, [])
                self.assertEqual(merged.lines[0].coverage, "excluded")
                self.assertFalse(merged.lines[0].related)

    def test_safe_review_cannot_rescue_an_unselected_line(self) -> None:
        review = CaseAnalysis(lines=[decision(
            1,
            coverage="covered",
            related=True,
            estimate=300.0,
            conservative=250.0,
            confidence=0.90,
        )])

        merged, rescued = merge_coverage_review(self.preliminary, review, set())

        self.assertEqual(rescued, [])
        self.assertEqual(merged.lines[0].coverage, "excluded")


class ExclusionReviewIntegrationTests(unittest.TestCase):
    def test_pricing_constants_and_submission_payload_shape_are_unchanged(self) -> None:
        analysis = CaseAnalysis(lines=[decision(1)])

        self.assertEqual((CHARGE_FRACTION, LIMIT_FRACTION, MIN_CHARGE), (0.90, 1.00, 50.0))
        payload = payload_for(analysis, [1])
        self.assertEqual(
            set(payload[0]),
            {"index", "charge_price", "acceptance_limit"},
        )

    def test_existing_second_pass_records_reasons_explanation_and_rescue(self) -> None:
        case_dir = ROOT / "cases" / "case_15"
        preliminary = CaseAnalysis.model_validate_json(
            (ROOT / "ledger" / "game_15_analysis.json").read_text()
        )
        plan = exclusion_review_plan(preliminary, 15, case_dir)
        self.assertEqual([candidate.line.index for candidate in plan], [9])

        reviewed = CoverageReviewAnalysis(lines=[CoverageReviewDecision(
            index=9,
            coverage="uncertain",
            related=True,
            estimated_fair_gross=600.0,
            conservative_fair_gross=500.0,
            confidence=0.80,
            quantity_semantics="measured",
            scope_components=["remove damaged insulation", "dispose insulation"],
            betterment_applied=False,
            covered_baseline_gross=0.0,
            charge_price=0.0,
            acceptance_limit=0.0,
            exclusion_consistency_explanation=(
                "Line 8 covers identical removal work; no policy or invoice evidence "
                "supports excluding the larger measured quantity on line 9."
            ),
        )])
        client = unittest.mock.Mock()
        client.responses.create.return_value = SimpleNamespace(
            output_text=reviewed.model_dump_json()
        )

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(claim_runner, "ARTIFACTS", Path(tmp)),
                patch.object(claim_runner, "model_client", return_value=client),
            ):
                merged, rescued = review_low_confidence_zeros(
                    15,
                    case_dir,
                    preliminary,
                    timeout=5.0,
                    plan=plan,
                )

            self.assertEqual(client.responses.create.call_count, 1)
            self.assertEqual(rescued, [9])
            self.assertEqual(
                next(line for line in merged.lines if line.index == 9).coverage,
                "uncertain",
            )

            call = client.responses.create.call_args.kwargs
            self.assertIn("exclusion_consistency_explanation", json.dumps(call["text"]))
            self.assertIn('"index": 8', call["input"])
            self.assertIn('"index": 9', call["input"])

            diagnostic_path = (
                Path(tmp) / "game_15_exclusion_consistency_audit.json"
            )
            diagnostic = json.loads(diagnostic_path.read_text())
            record = diagnostic["candidates"][0]
            self.assertEqual(diagnostic["status"], "completed")
            self.assertEqual(diagnostic["requested_indices"], [9])
            self.assertTrue(record["why_flagged"])
            self.assertEqual(record["original_decision"]["confidence"], 0.90)
            self.assertEqual(record["reviewed_decision"]["coverage"], "uncertain")
            self.assertIn("Line 8", record["reviewer_consistency_explanation"])
            self.assertTrue(record["rescue_applied"])
            self.assertEqual(record["rescue_applied_scope"], "reviewed_analysis_only")
            self.assertIsNone(diagnostic["submission_landed"])
            self.assertIsNone(record["rescue_landed_in_submission"])

            # The merge is distinct from the live replacement. A failed/late
            # publish must be recorded without erasing the useful reviewed result.
            claim_runner._record_exclusion_audit_submission(
                15, publish_requested=True, landed=False
            )
            diagnostic = json.loads(diagnostic_path.read_text())
            record = diagnostic["candidates"][0]
            self.assertTrue(record["rescue_applied"])
            self.assertFalse(diagnostic["submission_landed"])
            self.assertFalse(record["rescue_landed_in_submission"])
            self.assertFalse(list(Path(tmp).glob("*submitted*")))


if __name__ == "__main__":
    unittest.main()
