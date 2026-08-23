"""The rescue gate must not discard evidence-backed medium-confidence rescues.

Game 47 line 12 is the case on record. The auditor returned related=true,
coverage=uncertain, central 765 and conservative 648 at confidence 0.50; the
public threshold was at least 837.90. A flat 0.60 confidence floor rejected it,
nothing was published, and the line settled at -9,534.

These tests pin the new band from both sides: the evidence-backed rescue lands
with a conservative reviewer limit, and nothing else about the gate moves.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import claim_runner as cr
from claim_runner import (
    CaseAnalysis,
    LineDecision,
    REVIEW_IMPLIED_THRESHOLD,
    REVIEW_RESCUE_CONFIDENCE,
    REVIEW_RESCUE_MIN_CONFIDENCE,
    exclusion_review_plan,
    merge_coverage_review,
    payload_for,
)

ARTIFACTS = ROOT / "artifacts"
CASES = ROOT / "cases"


def analysis(name: str) -> CaseAnalysis:
    return CaseAnalysis.model_validate(json.loads((ARTIFACTS / name).read_text()))


def review(name: str) -> CaseAnalysis:
    blob = json.loads((ARTIFACTS / name).read_text())
    return CaseAnalysis(lines=[LineDecision.model_validate(line) for line in blob["lines"]])


def zero(index: int, confidence: float = 0.30) -> LineDecision:
    return LineDecision(
        index=index, coverage="excluded", related=False,
        estimated_fair_gross=0.0, conservative_fair_gross=0.0,
        confidence=confidence, charge_price=cr.MIN_CHARGE, acceptance_limit=0.0,
    )


def rescue(index: int, confidence: float, estimate: float = 300.0,
           conservative: float = 250.0, coverage: str = "uncertain") -> LineDecision:
    return LineDecision(
        index=index, coverage=coverage, related=True,
        estimated_fair_gross=estimate, conservative_fair_gross=conservative,
        confidence=confidence, charge_price=0.0, acceptance_limit=0.0,
    )


class Game47RegressionTests(unittest.TestCase):
    """The exact line the old gate threw away, from the saved artifacts."""

    def setUp(self) -> None:
        self.preliminary = analysis("game_47_analysis_prelim.json")
        self.review = review("game_47_analysis_coverage_review.json")
        self.reviewed = {line.index: line for line in self.review.lines}

    def test_the_saved_review_is_the_case_this_change_is_about(self) -> None:
        line = self.reviewed[12]
        self.assertEqual(line.coverage, "uncertain")
        self.assertTrue(line.related)
        self.assertEqual(line.confidence, 0.50)
        self.assertEqual(line.estimated_fair_gross, 765.0)
        self.assertEqual(line.conservative_fair_gross, 648.0)
        # Squarely inside the new band, and rejected by the old floor.
        self.assertLess(line.confidence, REVIEW_RESCUE_CONFIDENCE)
        self.assertGreaterEqual(line.confidence, REVIEW_RESCUE_MIN_CONFIDENCE)

    def test_the_deterministic_plan_already_had_the_retrieval_support(self) -> None:
        plan = exclusion_review_plan(self.preliminary, 47, CASES / "case_47")
        support = {c.line.index: c.historical_comparable_value for c in plan}

        self.assertIn(12, support)
        self.assertGreaterEqual(support[12], REVIEW_IMPLIED_THRESHOLD)

    def test_the_rescue_now_lands_with_a_conservative_reviewer_limit(self) -> None:
        merged, rescued = merge_coverage_review(
            self.preliminary, self.review, {12, 16},
            evidence={12: 593.37, 16: 28.65},
        )

        self.assertEqual(rescued, [12])
        line = {item.index: item for item in merged.lines}[12]
        self.assertEqual(line.coverage, "uncertain")
        self.assertTrue(line.related)
        # Charge from the central estimate: over-charging costs the issuer nothing.
        self.assertEqual(line.charge_price, round(cr.CHARGE_FRACTION * 765.0, 2))
        # Limit clamped to the review's conservative value, not 1.00 x central.
        self.assertEqual(line.acceptance_limit, 648.0)
        self.assertLess(line.acceptance_limit, 765.0)

    def test_the_confirmed_exclusion_in_the_same_case_still_stands(self) -> None:
        # Line 16 is given deliberately enormous support: evidence must never be
        # able to overturn an auditor that still says excluded and unrelated.
        merged, rescued = merge_coverage_review(
            self.preliminary, self.review, {12, 16},
            evidence={12: 593.37, 16: 1_000_000.0},
        )
        self.assertNotIn(16, rescued)
        line = {item.index: item for item in merged.lines}[16]
        self.assertEqual(line.coverage, "excluded")
        self.assertEqual(line.acceptance_limit, 0.0)

    def test_the_old_gate_would_still_have_rejected_it(self) -> None:
        reason = cr._coverage_rescue_rejection_reason(
            {line.index: line for line in self.preliminary.lines}[12],
            self.reviewed[12],
            evidence=0.0,
        )
        self.assertIsNotNone(reason)
        self.assertIn("historical comparable", reason)


class MediumBandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.preliminary = CaseAnalysis(lines=[zero(1)])

    def merge(self, line: LineDecision, evidence: float):
        return merge_coverage_review(
            self.preliminary, CaseAnalysis(lines=[line]), {1}, evidence={1: evidence}
        )

    def test_evidence_backed_medium_confidence_is_rescued(self) -> None:
        merged, rescued = self.merge(rescue(1, 0.50), evidence=593.37)
        self.assertEqual(rescued, [1])
        self.assertEqual(merged.lines[0].acceptance_limit, 250.0)
        self.assertEqual(merged.lines[0].charge_price, 270.0)

    def test_medium_confidence_without_evidence_is_not_rescued(self) -> None:
        merged, rescued = self.merge(rescue(1, 0.50), evidence=50.0)
        self.assertEqual(rescued, [])
        self.assertEqual(merged.lines[0].coverage, "excluded")
        self.assertEqual(merged.lines[0].acceptance_limit, 0.0)

    def test_evidence_exactly_at_the_threshold_is_enough(self) -> None:
        _, rescued = self.merge(rescue(1, 0.50), evidence=REVIEW_IMPLIED_THRESHOLD)
        self.assertEqual(rescued, [1])

    def test_evidence_just_under_the_threshold_is_not(self) -> None:
        _, rescued = self.merge(rescue(1, 0.50), evidence=REVIEW_IMPLIED_THRESHOLD - 0.01)
        self.assertEqual(rescued, [])

    def test_below_the_band_floor_no_amount_of_evidence_rescues(self) -> None:
        for confidence in (0.0, 0.20, 0.39, 0.399):
            with self.subTest(confidence=confidence):
                _, rescued = self.merge(rescue(1, confidence), evidence=100_000.0)
                self.assertEqual(rescued, [])

    def test_missing_evidence_defaults_to_no_medium_band_rescue(self) -> None:
        merged, rescued = merge_coverage_review(
            self.preliminary, CaseAnalysis(lines=[rescue(1, 0.50)]), {1}
        )
        self.assertEqual(rescued, [])

    def test_a_protected_exclusion_is_never_rescued_by_evidence(self) -> None:
        merged, rescued = merge_coverage_review(
            self.preliminary, CaseAnalysis(lines=[rescue(1, 0.50)]), {1},
            protected_indices={1}, evidence={1: 10_000.0},
        )
        self.assertEqual(rescued, [])

    def test_every_pre_existing_guard_still_rejects_in_the_medium_band(self) -> None:
        unsafe = {
            "unrelated": rescue(1, 0.50), "still excluded": rescue(1, 0.50),
            "zero central": rescue(1, 0.50, estimate=0.0, conservative=0.0),
            "zero conservative": rescue(1, 0.50, conservative=0.0),
        }
        unsafe["unrelated"].related = False
        unsafe["still excluded"].coverage = "excluded"
        unsafe["still excluded"].related = False
        for label, line in unsafe.items():
            with self.subTest(label=label):
                _, rescued = self.merge(line, evidence=10_000.0)
                self.assertEqual(rescued, [])


class FullConfidenceBandIsUnchangedTests(unittest.TestCase):
    def setUp(self) -> None:
        self.preliminary = CaseAnalysis(lines=[zero(1)])

    def test_high_confidence_still_prices_both_sides_from_the_central_estimate(self) -> None:
        for evidence in (0.0, 50.0, 5_000.0):
            with self.subTest(evidence=evidence):
                merged, rescued = merge_coverage_review(
                    self.preliminary, CaseAnalysis(lines=[rescue(1, 0.70)]), {1},
                    evidence={1: evidence},
                )
                self.assertEqual(rescued, [1])
                # Unchanged behaviour: 0.90 x central and 1.00 x central.
                self.assertEqual(merged.lines[0].charge_price, 270.0)
                self.assertEqual(merged.lines[0].acceptance_limit, 300.0)

    def test_the_gate_boundary_itself_is_the_full_band(self) -> None:
        merged, rescued = merge_coverage_review(
            self.preliminary, CaseAnalysis(lines=[rescue(1, REVIEW_RESCUE_CONFIDENCE)]), {1},
            evidence={1: 0.0},
        )
        self.assertEqual(rescued, [1])
        self.assertEqual(merged.lines[0].acceptance_limit, 300.0)


class UnchangedInvariantTests(unittest.TestCase):
    def test_a_review_can_still_never_erase_a_live_price(self) -> None:
        priced = LineDecision(
            index=1, coverage="covered", related=True,
            estimated_fair_gross=400.0, conservative_fair_gross=300.0,
            confidence=0.8, charge_price=360.0, acceptance_limit=400.0,
        )
        erasure = LineDecision(
            index=1, coverage="excluded", related=False,
            estimated_fair_gross=0.0, conservative_fair_gross=0.0,
            confidence=0.99, charge_price=0.0, acceptance_limit=0.0,
        )
        merged, rescued = merge_coverage_review(
            CaseAnalysis(lines=[priced]), CaseAnalysis(lines=[erasure]), {1},
            evidence={1: 10_000.0},
        )
        self.assertEqual(rescued, [])
        self.assertEqual(merged.lines[0].coverage, "covered")
        self.assertEqual(merged.lines[0].acceptance_limit, 400.0)

    def test_an_unselected_line_is_still_untouchable(self) -> None:
        merged, rescued = merge_coverage_review(
            CaseAnalysis(lines=[zero(1)]), CaseAnalysis(lines=[rescue(1, 0.95)]), set(),
            evidence={1: 10_000.0},
        )
        self.assertEqual(rescued, [])
        self.assertEqual(merged.lines[0].coverage, "excluded")

    def test_lines_the_review_never_saw_keep_their_exact_pricing(self) -> None:
        untouched = LineDecision(
            index=2, coverage="covered", related=True,
            estimated_fair_gross=500.0, conservative_fair_gross=400.0,
            confidence=0.9, charge_price=0.0, acceptance_limit=0.0,
        )
        merged, _ = merge_coverage_review(
            CaseAnalysis(lines=[zero(1), untouched]),
            CaseAnalysis(lines=[rescue(1, 0.50)]), {1}, evidence={1: 593.37},
        )
        line = {item.index: item for item in merged.lines}[2]
        self.assertEqual(line.charge_price, round(cr.CHARGE_FRACTION * 500.0, 2))
        self.assertEqual(line.acceptance_limit, round(cr.LIMIT_FRACTION * 500.0, 2))

    def test_the_payload_shape_is_unchanged(self) -> None:
        merged, _ = merge_coverage_review(
            CaseAnalysis(lines=[zero(1)]), CaseAnalysis(lines=[rescue(1, 0.50)]), {1},
            evidence={1: 593.37},
        )
        payload = payload_for(merged, [1])
        self.assertEqual(payload, [{"index": 1, "charge_price": 270.0,
                                    "acceptance_limit": 250.0}])

    def test_no_pricing_constant_moved(self) -> None:
        self.assertEqual(cr.CHARGE_FRACTION, 0.90)
        self.assertEqual(cr.LIMIT_FRACTION, 1.00)
        self.assertEqual(cr.MIN_CHARGE, 50.0)
        self.assertEqual(cr.REVIEW_RESCUE_CONFIDENCE, 0.60)
        self.assertEqual(cr.REVIEW_RESCUE_MIN_CONFIDENCE, 0.40)
        self.assertEqual(cr.REVIEW_IMPLIED_THRESHOLD, 200.0)
        self.assertEqual(cr.LOW_CONFIDENCE_ZERO, 0.35)
        self.assertEqual(cr.MAX_COVERAGE_REVIEW_LINES, 4)


class OtherSavedReviewsAreUnaffectedTests(unittest.TestCase):
    """Games 15, 25 and 46: the gate must not change any of their outcomes."""

    def test_game_46_confirmed_exclusion_stays_excluded(self) -> None:
        preliminary = analysis("game_46_analysis_prelim.json")
        reviewed = review("game_46_analysis_coverage_review.json")
        merged, rescued = merge_coverage_review(
            preliminary, reviewed, {5}, evidence={5: 81.0}
        )
        self.assertEqual(rescued, [])
        self.assertEqual({l.index: l for l in merged.lines}[5].acceptance_limit, 0.0)

    def test_game_25_rescues_are_all_in_the_full_band_and_unchanged(self) -> None:
        preliminary = analysis("game_25_analysis_prelim.json")
        reviewed = review("game_25_analysis_coverage_review.json")
        merged, rescued = merge_coverage_review(
            preliminary, reviewed, {1, 2, 3}, evidence={1: 674.87, 2: 52.79, 3: 64.46}
        )
        self.assertEqual(rescued, [1, 2, 3])
        priced = {l.index: l for l in merged.lines}
        # All three were >= 0.60, so both prices come from the central estimate
        # exactly as they would have before this change.
        self.assertEqual(priced[1].acceptance_limit, 320.0)
        self.assertEqual(priced[2].acceptance_limit, 40.0)
        self.assertEqual(priced[3].acceptance_limit, 60.0)

    def test_game_15_confirmed_exclusion_stays_excluded(self) -> None:
        preliminary = analysis("game_15_analysis_local_prelim.json")
        reviewed = review("game_15_analysis_local_coverage_review.json")
        merged, rescued = merge_coverage_review(
            preliminary, reviewed, {10}, evidence={10: 49.92}
        )
        self.assertEqual(rescued, [])


if __name__ == "__main__":
    unittest.main()
