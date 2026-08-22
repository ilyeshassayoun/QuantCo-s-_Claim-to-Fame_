"""The transitions the runner must make when something goes wrong.

The recovery order is

    last unambiguous generation > retrieval fallback > insurance > nothing

and the invariant that matters most is that a weaker generation never replaces a
stronger one that already landed.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import claim_runner
from claim_runner import (
    MIN_CHARGE,
    RoundSubmitter,
    invoice_indices_from_text,
    with_retries,
)

ROOT = Path(__file__).resolve().parents[1]


class BoundedRetryTests(unittest.TestCase):
    def test_a_transient_failure_is_retried(self) -> None:
        attempts = []

        def flaky():
            attempts.append(1)
            if len(attempts) < 3:
                raise RuntimeError("connection reset")
            return "ok"

        self.assertEqual(with_retries(flaky, attempts=3, delay=0), "ok")
        self.assertEqual(len(attempts), 3)

    def test_retries_are_bounded_and_the_last_error_is_raised(self) -> None:
        attempts = []

        def always_fails():
            attempts.append(1)
            raise RuntimeError("still down")

        with self.assertRaisesRegex(RuntimeError, "still down"):
            with_retries(always_fails, attempts=3, delay=0)
        self.assertEqual(len(attempts), 3)

    def test_an_expired_deadline_stops_further_attempts(self) -> None:
        """Inside a 60s window a retry that cannot finish is worse than failing."""
        attempts = []

        def slow():
            attempts.append(1)
            raise RuntimeError("timeout")

        with self.assertRaises(RuntimeError):
            with_retries(slow, attempts=5, delay=0, deadline=lambda: -1.0)
        self.assertEqual(attempts, [])


class InvoiceIndexRecoveryTests(unittest.TestCase):
    def test_text_recovery_matches_the_coordinate_reader(self) -> None:
        for game in (17, 24):
            case = ROOT / "cases" / f"case_{game:02d}"
            self.assertEqual(
                invoice_indices_from_text(case),
                claim_runner.invoice_indices(case),
                f"game {game}",
            )

    def test_a_non_contiguous_recovery_is_refused_rather_than_guessed(self) -> None:
        # Game 11 prints 1-11 and 13-23. An invented line 12 would fail payload
        # validation and take the whole submission down, so recovery declines.
        self.assertEqual(invoice_indices_from_text(ROOT / "cases" / "case_11"), [])


class SubmissionOrderTests(unittest.TestCase):
    """`RoundSubmitter` owns every write, so the ordering cannot be bypassed."""

    def setUp(self) -> None:
        self.sent = []
        self._submit = claim_runner.submit
        self._save = claim_runner.save_submission_artifact
        claim_runner.submit = lambda game_id, payload, deadline=None: self.sent.append((game_id, payload)) or payload
        claim_runner.save_submission_artifact = lambda *a, **k: None

    def tearDown(self) -> None:
        claim_runner.submit = self._submit
        claim_runner.save_submission_artifact = self._save

    @staticmethod
    def payload(indices, charge=100.0, limit=0.0):
        return [{"index": i, "charge_price": charge, "acceptance_limit": limit} for i in indices]

    def submitter(self, printed=(1, 2)):
        return RoundSubmitter(1, list(printed), do_submit=True, elapsed=lambda: 5.0)

    def test_a_weaker_generation_never_replaces_a_stronger_one(self) -> None:
        s = self.submitter()

        self.assertTrue(s.publish("prelim", self.payload([1, 2])))
        self.assertFalse(s.publish("retrieval", self.payload([1, 2])))
        self.assertFalse(s.publish("insurance", self.payload([1, 2])))

        self.assertEqual(s.best_stage, "prelim")
        self.assertEqual(len(self.sent), 1)

    def test_a_stronger_generation_does_replace_a_weaker_one(self) -> None:
        s = self.submitter()

        self.assertTrue(s.publish("insurance", self.payload([1, 2], charge=MIN_CHARGE)))
        self.assertTrue(s.publish("retrieval", self.payload([1, 2], charge=180.0)))
        self.assertTrue(s.publish("prelim", self.payload([1, 2], charge=240.0, limit=260.0)))

        self.assertEqual(s.best_stage, "prelim")
        self.assertEqual([stage for stage, _ in s.history], ["insurance", "retrieval", "prelim"])

    def test_an_invalid_payload_is_never_sent_and_leaves_the_previous_stage(self) -> None:
        s = self.submitter()
        s.publish("insurance", self.payload([1, 2], charge=MIN_CHARGE))

        # Missing line 2: validation must refuse it rather than submit a partial set.
        self.assertFalse(s.publish("prelim", self.payload([1])))

        self.assertEqual(s.best_stage, "insurance")
        self.assertEqual(len(self.sent), 1)

    def test_a_failed_put_does_not_record_a_generation(self) -> None:
        def exploding(game_id, payload, deadline=None):
            raise RuntimeError("PUT timed out")

        claim_runner.submit = exploding
        s = self.submitter()

        self.assertFalse(s.publish("prelim", self.payload([1, 2])))
        self.assertIsNone(s.best_stage)

    def test_a_late_replacement_is_refused_to_protect_what_landed(self) -> None:
        s = RoundSubmitter(1, [1, 2], do_submit=True, elapsed=lambda: 58.0)
        s.best_stage = "insurance"

        self.assertFalse(s.publish("prelim", self.payload([1, 2])))
        self.assertEqual(s.best_stage, "insurance")

    def test_the_first_generation_still_lands_late_rather_than_nothing(self) -> None:
        # With nothing submitted yet, a late payload beats no payload.
        s = RoundSubmitter(1, [1, 2], do_submit=True, elapsed=lambda: 58.0)

        self.assertTrue(s.publish("prelim", self.payload([1, 2])))

    def test_a_dry_run_never_writes(self) -> None:
        s = RoundSubmitter(1, [1, 2], do_submit=False, elapsed=lambda: 5.0)

        self.assertFalse(s.publish("prelim", self.payload([1, 2])))
        self.assertEqual(self.sent, [])


class KeyFetchTests(unittest.TestCase):
    def test_a_response_without_a_key_is_an_error_not_a_none(self) -> None:
        original = claim_runner.api_session

        class FakeResponse:
            ok = True

            @staticmethod
            def json():
                return {"detail": "not ready"}

        class FakeSession:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get(self, *a, **k):
                return FakeResponse()

        claim_runner.api_session = lambda: FakeSession()
        try:
            with self.assertRaisesRegex(RuntimeError, "no decryption_key"):
                claim_runner.get_key(1)
        finally:
            claim_runner.api_session = original


class RetrievalFallbackRegressionTests(unittest.TestCase):
    """A completed case pinned end to end, so the pricing cannot drift silently."""

    def test_game_24_prices_from_history_before_it(self) -> None:
        prices = claim_runner.retrieval_prices(
            24, ROOT / "cases" / "case_24", list(range(1, 12))
        )

        self.assertEqual(sorted(prices), list(range(1, 12)))
        self.assertTrue(all(value >= MIN_CHARGE for value in prices.values()))
        # Line 3 reinstates parquet and skirting: the comparables put it near
        # 1,000, far above the flat floor the insurance payload would have used.
        self.assertGreater(prices[3], 500.0)
        # Line 11 has no confident comparable and must stay conservative.
        self.assertLess(prices[11], 300.0)

    def test_pricing_only_ever_reads_earlier_rounds(self) -> None:
        import historical_retrieval

        history = historical_retrieval._history_before(
            24, str(claim_runner.ROOT / "backtest_cache"), str(claim_runner.CASES)
        )

        self.assertTrue(history)
        self.assertTrue(all(item.game < 24 for item in history))

    def test_reviewer_limits_use_only_positive_lower_tail_evidence(self) -> None:
        import historical_retrieval

        decisions = historical_retrieval.decisions_from_history(
            24, ROOT / "cases" / "case_24", floor=MIN_CHARGE
        )
        matched = [decision for decision in decisions.values() if decision.match_count]

        self.assertTrue(matched)
        self.assertTrue(any(decision.limit > 0 for decision in matched))
        self.assertTrue(all(
            decision.limit <= decision.threshold_low + 1e-9 for decision in matched
        ))


class InsurancePayloadTests(unittest.TestCase):
    """The payload that stands if everything after it fails."""

    def test_it_is_priced_from_history_not_left_at_the_flat_floor(self) -> None:
        case = ROOT / "cases" / "case_24"
        printed = claim_runner.invoice_indices(case)

        payload = claim_runner.insurance_payload(24, case, printed)

        self.assertEqual([item["index"] for item in payload], printed)
        self.assertTrue(any(item["charge_price"] > MIN_CHARGE for item in payload))

    def test_matched_lines_receive_safe_nonzero_limits(self) -> None:
        case = ROOT / "cases" / "case_24"
        payload = claim_runner.insurance_payload(24, case, claim_runner.invoice_indices(case))

        self.assertTrue(any(item["acceptance_limit"] > 0.0 for item in payload))
        self.assertTrue(all(item["acceptance_limit"] >= 0.0 for item in payload))

    def test_pricing_failure_degrades_to_the_flat_floor(self) -> None:
        import historical_retrieval

        original = historical_retrieval.decisions_from_history
        historical_retrieval.decisions_from_history = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("index unavailable")
        )
        try:
            payload = claim_runner.insurance_payload(24, ROOT / "cases" / "case_24", [1, 2, 3])
        finally:
            historical_retrieval.decisions_from_history = original

        self.assertEqual(
            payload,
            [{"index": i, "charge_price": MIN_CHARGE, "acceptance_limit": 0.0} for i in (1, 2, 3)],
        )

    def test_an_unchanged_payload_is_not_resent(self) -> None:
        sent = []
        original = claim_runner.submit
        original_save = claim_runner.save_submission_artifact
        claim_runner.submit = lambda g, p, deadline=None: sent.append(p) or p
        claim_runner.save_submission_artifact = lambda *a, **k: None
        try:
            s = RoundSubmitter(1, [1], do_submit=True, elapsed=lambda: 5.0)
            payload = [{"index": 1, "charge_price": 50.0, "acceptance_limit": 0.0}]
            self.assertTrue(s.publish("insurance", payload))
            # The retrieval fallback recomputes the same numbers; there is nothing
            # to gain from a second identical PUT.
            self.assertFalse(s.publish("retrieval", list(payload)))
        finally:
            claim_runner.submit = original
            claim_runner.save_submission_artifact = original_save

        self.assertEqual(len(sent), 1)


class ResolverFailureTests(unittest.TestCase):
    """Game 36 lost its model payload to five consecutive DNS errors."""

    def test_a_resolver_error_is_treated_as_a_fast_failure(self) -> None:
        self.assertTrue(claim_runner.is_fast_failure(
            Exception("[Errno 8] nodename nor servname provided, or not known")))
        self.assertTrue(claim_runner.is_fast_failure(Exception("Connection error.")))
        self.assertTrue(claim_runner.is_fast_failure(Exception("Connection reset by peer")))

    def test_a_timeout_is_never_retried_in_place(self) -> None:
        # A timeout has already spent the model budget; retrying spends it twice.
        self.assertFalse(claim_runner.is_fast_failure(Exception("Request timed out.")))

    def test_an_unrelated_error_is_not_retried(self) -> None:
        self.assertFalse(claim_runner.is_fast_failure(ValueError("invalid json")))

    def test_a_resolver_blip_is_recovered_without_unwinding_the_round(self) -> None:
        attempts = []

        def flaky():
            attempts.append(1)
            if len(attempts) < 3:
                raise Exception("[Errno 8] nodename nor servname provided, or not known")
            return "analysis"

        result = claim_runner.retry_fast_failures(flaky, attempts=3, delay=0)

        self.assertEqual(result, "analysis")
        self.assertEqual(len(attempts), 3)

    def test_a_timeout_propagates_immediately(self) -> None:
        attempts = []

        def slow():
            attempts.append(1)
            raise Exception("Request timed out.")

        with self.assertRaisesRegex(Exception, "timed out"):
            claim_runner.retry_fast_failures(slow, attempts=3, delay=0)
        self.assertEqual(len(attempts), 1)

    def test_the_client_is_reused_so_the_resolver_is_asked_once(self) -> None:
        self.assertIs(claim_runner.model_client(50.0), claim_runner.model_client(50.0))


class CoverageGateTests(unittest.TestCase):
    """The critic must actually fire on the exclusions that cost us money."""

    @staticmethod
    def zeroed(index, confidence=0.9):
        from claim_runner import CaseAnalysis, LineDecision

        return CaseAnalysis(lines=[LineDecision(
            index=index, coverage="excluded", related=False,
            estimated_fair_gross=0, conservative_fair_gross=0,
            confidence=confidence, charge_price=0, acceptance_limit=0,
        )])

    @staticmethod
    def game_33():
        import json

        from claim_runner import CaseAnalysis

        return CaseAnalysis(**json.loads(
            (ROOT / "artifacts" / "game_33_analysis_prelim.json").read_text()))

    def test_the_old_confidence_gate_would_have_missed_game_33(self) -> None:
        """The model zeroed all six lines at high confidence; two were worth 500+."""
        from claim_runner import LOW_CONFIDENCE_ZERO

        by_confidence = [
            line.index for line in self.game_33().lines
            if line.confidence < LOW_CONFIDENCE_ZERO
            and (line.coverage == "excluded" or not line.related)
        ]

        self.assertEqual(by_confidence, [])

    def test_the_retrieval_gate_flags_the_lines_that_had_real_value(self) -> None:
        from claim_runner import coverage_review_candidates

        flagged = [
            line.index for line in
            coverage_review_candidates(self.game_33(), 33, ROOT / "cases" / "case_33")
        ]

        # Lines 1 and 2 settled with thresholds of at least 536 and 837.
        self.assertIn(1, flagged)
        self.assertIn(2, flagged)

    def test_candidates_are_ranked_by_implied_value(self) -> None:
        import historical_retrieval
        from claim_runner import coverage_review_candidates

        flagged = coverage_review_candidates(self.game_33(), 33, ROOT / "cases" / "case_33")
        implied = historical_retrieval.price_from_history(
            33, ROOT / "cases" / "case_33", floor=0.0)
        values = [implied[line.index] for line in flagged]

        self.assertEqual(values, sorted(values, reverse=True))

    def test_a_priced_line_is_never_a_candidate(self) -> None:
        from claim_runner import CaseAnalysis, LineDecision, coverage_review_candidates

        analysis = CaseAnalysis(lines=[LineDecision(
            index=1, coverage="covered", related=True,
            estimated_fair_gross=800, conservative_fair_gross=700,
            confidence=0.2, charge_price=720, acceptance_limit=800,
        )])

        self.assertEqual(
            coverage_review_candidates(analysis, 33, ROOT / "cases" / "case_33"), []
        )

    def test_retrieval_failure_uses_scope_priors_as_well_as_confidence(self) -> None:
        import historical_retrieval
        from claim_runner import coverage_review_candidates

        original = historical_retrieval.price_from_history
        historical_retrieval.price_from_history = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("index unavailable")
        )
        try:
            low = coverage_review_candidates(self.zeroed(1, confidence=0.1), 33,
                                             ROOT / "cases" / "case_33")
            high = coverage_review_candidates(self.zeroed(1, confidence=0.95), 33,
                                              ROOT / "cases" / "case_33")
        finally:
            historical_retrieval.price_from_history = original

        self.assertEqual([line.index for line in low], [1])
        # Case 33 line 1 is damage assessment/inspection, so its high-value
        # scope prior forces a review even though model confidence was high.
        self.assertEqual([line.index for line in high], [1])


class WarmupTests(unittest.TestCase):
    """DNS is resolved before the clock starts, not inside the window."""

    def test_a_warmup_failure_never_raises(self) -> None:
        original = claim_runner.model_client
        claim_runner.model_client = lambda timeout: (_ for _ in ()).throw(
            RuntimeError("nodename nor servname provided")
        )
        try:
            self.assertFalse(claim_runner.warm_model_connection())
        finally:
            claim_runner.model_client = original

    def test_a_failed_warmup_is_retried_within_the_window(self) -> None:
        """Marking a round warmed after a failure would waste the whole point."""
        calls = []

        def failing():
            calls.append(1)
            return False

        warmed_for = None
        # Simulate the poll loop across the warm-up window.
        for seconds_away in (58.0, 50.0, 40.0, 30.0):
            if claim_runner.WARMUP_WINDOW[0] <= seconds_away <= claim_runner.WARMUP_WINDOW[1] \
                    and warmed_for != 38:
                if failing():
                    warmed_for = 38

        self.assertEqual(len(calls), 4)
        self.assertIsNone(warmed_for)

    def test_a_successful_warmup_is_not_repeated(self) -> None:
        calls = []

        def succeeding():
            calls.append(1)
            return True

        warmed_for = None
        for seconds_away in (58.0, 50.0, 40.0, 30.0):
            if claim_runner.WARMUP_WINDOW[0] <= seconds_away <= claim_runner.WARMUP_WINDOW[1] \
                    and warmed_for != 38:
                if succeeding():
                    warmed_for = 38

        self.assertEqual(len(calls), 1)
        self.assertEqual(warmed_for, 38)

    def test_the_window_sits_before_the_round_opens(self) -> None:
        low, high = claim_runner.WARMUP_WINDOW

        self.assertGreater(low, 0)
        self.assertLess(high, 120)
        self.assertLess(low, high)


if __name__ == "__main__":
    unittest.main()
