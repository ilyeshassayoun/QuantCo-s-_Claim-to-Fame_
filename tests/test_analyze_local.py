from __future__ import annotations

import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import claim_runner
from pydantic import ValidationError

from claim_runner import (
    CaseAnalysis,
    IncompleteModelResponseError,
    LineDecision,
)


def analysis(estimate: float) -> CaseAnalysis:
    return CaseAnalysis(lines=[LineDecision(
        index=1,
        coverage="covered",
        related=True,
        estimated_fair_gross=estimate,
        conservative_fair_gross=estimate * 0.8,
        confidence=0.8,
        charge_price=estimate * 0.72,
        acceptance_limit=estimate,
    )])


def incomplete_response_error(
    reason: str = "max_output_tokens",
    max_output_tokens: int = 10_000,
) -> IncompleteModelResponseError:
    return IncompleteModelResponseError(
        status="incomplete",
        reason=reason,
        output_chars=10,
        max_output_tokens=max_output_tokens,
    )


class AnalyzeLocalTests(unittest.TestCase):
    def test_local_replay_uses_existing_case_and_never_enters_quantco_paths(self) -> None:
        preliminary = analysis(100.0)
        reviewed = analysis(120.0)
        review_plan = [object()]
        forbidden = AssertionError("QuantCo or submission path was called")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = root / "cases"
            case_dir = cases / "case_09"
            case_dir.mkdir(parents=True)
            artifacts = root / "artifacts"

            with (
                patch.object(claim_runner, "CASES", cases),
                patch.object(claim_runner, "ARTIFACTS", artifacts),
                patch.object(
                    claim_runner,
                    "analyze_case",
                    side_effect=[incomplete_response_error(), preliminary],
                ) as analyze,
                patch.object(
                    claim_runner,
                    "exclusion_review_plan",
                    return_value=review_plan,
                ) as plan,
                patch.object(
                    claim_runner,
                    "review_low_confidence_zeros",
                    return_value=(reviewed, [1]),
                ) as review,
                patch.object(claim_runner, "get_key", side_effect=forbidden),
                patch.object(claim_runner, "api_session", side_effect=forbidden),
                patch.object(claim_runner, "list_games", side_effect=forbidden),
                patch.object(claim_runner, "extract_case", side_effect=forbidden),
                patch.object(claim_runner, "submit", side_effect=forbidden),
                patch.object(claim_runner, "RoundSubmitter", side_effect=forbidden),
                self.assertLogs(level="INFO") as captured,
            ):
                result = claim_runner.analyze_local_game(9)

            self.assertEqual(result, reviewed)
            self.assertEqual(analyze.call_count, 2)
            self.assertEqual(analyze.call_args_list, [
                call(
                    9,
                    case_dir,
                    timeout=claim_runner.LOCAL_ANALYSIS_TIMEOUT,
                    stage="local_prelim",
                    max_output_tokens=claim_runner.LOCAL_ANALYSIS_MAX_OUTPUT_TOKENS,
                ),
                call(
                    9,
                    case_dir,
                    timeout=claim_runner.LOCAL_ANALYSIS_TIMEOUT,
                    stage="local_prelim",
                    max_output_tokens=(
                        claim_runner.LOCAL_ANALYSIS_RETRY_MAX_OUTPUT_TOKENS
                    ),
                ),
            ])
            plan.assert_called_once_with(preliminary, 9, case_dir)
            review.assert_called_once_with(
                9,
                case_dir,
                preliminary,
                timeout=claim_runner.LOCAL_EXCLUSION_REVIEW_TIMEOUT,
                plan=review_plan,
                artifact_stage="local",
            )
            logs = "\n".join(captured.output)
            self.assertIn("OFFLINE LOCAL REPLAY", logs)
            self.assertIn("retrying once", logs)

            reviewed_path = artifacts / "game_09_analysis_local_reviewed.json"
            self.assertTrue(reviewed_path.is_file())
            self.assertEqual(
                CaseAnalysis.model_validate(json.loads(reviewed_path.read_text())),
                reviewed,
            )
            self.assertFalse((artifacts / "game_09_analysis_local.json").exists())
            self.assertFalse((artifacts / "game_09_analysis_local_final.json").exists())

    def test_offline_review_timeout_keeps_the_preliminary_result(self) -> None:
        preliminary = analysis(100.0)
        review_plan = [object()]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = root / "cases"
            case_dir = cases / "case_09"
            case_dir.mkdir(parents=True)
            artifacts = root / "artifacts"

            with (
                patch.object(claim_runner, "CASES", cases),
                patch.object(claim_runner, "ARTIFACTS", artifacts),
                patch.object(
                    claim_runner, "analyze_case", return_value=preliminary
                ),
                patch.object(
                    claim_runner,
                    "exclusion_review_plan",
                    return_value=review_plan,
                ),
                patch.object(
                    claim_runner,
                    "review_low_confidence_zeros",
                    side_effect=TimeoutError("offline review timed out"),
                ) as review,
                self.assertLogs(level="ERROR") as captured,
            ):
                result = claim_runner.analyze_local_game(9)

            self.assertEqual(result, preliminary)
            review.assert_called_once_with(
                9,
                case_dir,
                preliminary,
                timeout=claim_runner.LOCAL_EXCLUSION_REVIEW_TIMEOUT,
                plan=review_plan,
                artifact_stage="local",
            )
            self.assertEqual(claim_runner.COVERAGE_REVIEW_CAP, 20.0)
            self.assertEqual(claim_runner.LOCAL_EXCLUSION_REVIEW_TIMEOUT, 90.0)
            self.assertIn(
                "saving preliminary analysis", "\n".join(captured.output)
            )
            saved = CaseAnalysis.model_validate_json(
                (artifacts / "game_09_analysis_local_reviewed.json").read_text()
            )
            self.assertEqual(saved, preliminary)

    def test_local_retry_is_capped_and_only_for_max_output_length(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = root / "cases"
            (cases / "case_09").mkdir(parents=True)

            for reason, expected_calls in (
                ("max_output_tokens", 2),
                ("content_filter", 1),
            ):
                failures = [incomplete_response_error(reason)]
                if reason == "max_output_tokens":
                    failures.append(incomplete_response_error(reason, 12_000))
                with self.subTest(reason=reason):
                    with (
                        patch.object(claim_runner, "CASES", cases),
                        patch.object(
                            claim_runner, "ARTIFACTS", root / "artifacts"
                        ),
                        patch.object(
                            claim_runner, "analyze_case", side_effect=failures
                        ) as analyze,
                    ):
                        with self.assertRaises(IncompleteModelResponseError):
                            claim_runner.analyze_local_game(9)

                        self.assertEqual(analyze.call_count, expected_calls)

    def test_analyze_case_default_and_override_reach_the_responses_api(self) -> None:
        self.assertEqual(
            inspect.signature(claim_runner.analyze_case)
            .parameters["max_output_tokens"]
            .default,
            5000,
        )
        completed = SimpleNamespace(
            status="completed",
            incomplete_details=None,
            error=None,
            output_text=analysis(100.0).model_dump_json(),
        )
        client = Mock()
        client.responses.create.side_effect = [completed, completed]

        with tempfile.TemporaryDirectory() as tmp:
            artifacts = Path(tmp) / "artifacts"
            case_dir = Path(tmp) / "case_09"
            case_dir.mkdir()
            with (
                patch.object(claim_runner, "ARTIFACTS", artifacts),
                patch.object(claim_runner, "invoice_indices", return_value=[]),
                patch.object(claim_runner, "text_context", return_value="local case"),
                patch.object(
                    claim_runner.historical_retrieval,
                    "historical_context",
                    return_value="",
                ),
                patch.object(claim_runner, "model_client", return_value=client),
                patch.object(claim_runner, "price_lines"),
            ):
                claim_runner.analyze_case(
                    9, case_dir, use_images=False, stage="local_prelim"
                )
                claim_runner.analyze_case(
                    9,
                    case_dir,
                    use_images=False,
                    stage="custom_budget",
                    max_output_tokens=7777,
                )

            self.assertEqual(
                [item.kwargs["max_output_tokens"] for item in client.responses.create.call_args_list],
                [5000, 7777],
            )
            self.assertTrue(
                (artifacts / "game_09_analysis_local_prelim.json").is_file()
            )
            self.assertFalse((artifacts / "game_09_analysis_local.json").exists())

    def test_incomplete_response_is_diagnosed_before_json_validation(self) -> None:
        response = SimpleNamespace(
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            error=None,
            output_text='{"lines":[',
        )
        client = Mock()
        client.responses.create.return_value = response

        with tempfile.TemporaryDirectory() as tmp:
            artifacts = Path(tmp) / "artifacts"
            case_dir = Path(tmp) / "case_09"
            case_dir.mkdir()
            with (
                patch.object(claim_runner, "ARTIFACTS", artifacts),
                patch.object(claim_runner, "invoice_indices", return_value=[]),
                patch.object(claim_runner, "text_context", return_value="local case"),
                patch.object(
                    claim_runner.historical_retrieval,
                    "historical_context",
                    return_value="",
                ),
                patch.object(claim_runner, "model_client", return_value=client),
                self.assertLogs(level="ERROR") as captured,
            ):
                with self.assertRaises(IncompleteModelResponseError) as raised:
                    claim_runner.analyze_case(
                        9,
                        case_dir,
                        use_images=False,
                        stage="local_prelim",
                        max_output_tokens=7000,
                    )

            self.assertEqual(raised.exception.reason, "max_output_tokens")
            self.assertEqual(client.responses.create.call_count, 1)
            diagnostics = "\n".join(captured.output)
            self.assertIn("status=incomplete", diagnostics)
            self.assertIn("incomplete_reason=max_output_tokens", diagnostics)
            self.assertIn("output_chars=10", diagnostics)
            self.assertIn("max_output_tokens=7000", diagnostics)
            self.assertFalse(
                (artifacts / "game_09_analysis_local_prelim.json").exists()
            )

    def test_completed_malformed_json_is_not_repaired_or_retried(self) -> None:
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(
            status="completed",
            incomplete_details=None,
            error=None,
            output_text='{"lines":[',
        )

        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp) / "case_09"
            case_dir.mkdir()
            with (
                patch.object(claim_runner, "ARTIFACTS", Path(tmp) / "artifacts"),
                patch.object(claim_runner, "invoice_indices", return_value=[]),
                patch.object(claim_runner, "text_context", return_value="local case"),
                patch.object(
                    claim_runner.historical_retrieval,
                    "historical_context",
                    return_value="",
                ),
                patch.object(claim_runner, "model_client", return_value=client),
            ):
                with self.assertRaises(ValidationError):
                    claim_runner.analyze_case(
                        9, case_dir, use_images=False, stage="local_prelim"
                    )

        self.assertEqual(client.responses.create.call_count, 1)

    def test_live_run_keeps_the_existing_budget_and_single_analysis_call(self) -> None:
        failure = incomplete_response_error(max_output_tokens=5000)
        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp) / "case_09"
            case_dir.mkdir()
            with (
                patch.object(claim_runner.time, "monotonic", return_value=0.0),
                patch.object(claim_runner, "get_key", return_value="key"),
                patch.object(claim_runner, "extract_case", return_value=case_dir),
                patch.object(claim_runner, "invoice_indices", return_value=[1]),
                patch.object(
                    claim_runner,
                    "insurance_payload",
                    return_value=[{
                        "index": 1,
                        "charge_price": 50.0,
                        "acceptance_limit": 0.0,
                    }],
                ),
                patch.object(claim_runner, "high_exposure_indices", return_value=[]),
                patch.object(
                    claim_runner, "analyze_case", side_effect=failure
                ) as analyze,
            ):
                with self.assertRaises(IncompleteModelResponseError):
                    claim_runner.run_game(9, False, started=0.0)

            analyze.assert_called_once_with(
                9,
                case_dir,
                use_images=True,
                effort="low",
                timeout=claim_runner.PRELIM_CAP,
                stage="prelim",
            )

    def test_missing_extracted_case_fails_before_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(claim_runner, "CASES", Path(tmp) / "cases"),
                patch.object(claim_runner, "analyze_case") as analyze,
            ):
                with self.assertRaisesRegex(
                    FileNotFoundError, "Extract the completed case"
                ):
                    claim_runner.analyze_local_game(14)

            analyze.assert_not_called()

    def test_cli_dispatches_analyze_local_without_live_commands(self) -> None:
        forbidden = AssertionError("existing live command was dispatched")
        with (
            patch.object(sys, "argv", ["claim_runner.py", "analyze-local", "12"]),
            patch.object(claim_runner, "setup_logging"),
            patch.object(claim_runner, "analyze_local_game") as local,
            patch.object(claim_runner, "extract_bundle", side_effect=forbidden),
            patch.object(claim_runner, "list_games", side_effect=forbidden),
            patch.object(claim_runner, "run_game", side_effect=forbidden),
            patch.object(claim_runner, "watch", side_effect=forbidden),
        ):
            claim_runner.main()

        local.assert_called_once_with(12)

    def test_model_client_does_not_require_the_quantco_credential(self) -> None:
        timeout = 731.0
        claim_runner._CLIENT_CACHE.pop(timeout, None)
        client = Mock()
        try:
            with (
                patch.dict(os.environ, {"OPENAI_API_KEY": "local-model-key"}, clear=True),
                patch.object(claim_runner, "load_dotenv"),
                patch.object(
                    claim_runner,
                    "credentials",
                    side_effect=AssertionError("TEAM_API_KEY was requested"),
                ),
                patch.object(claim_runner, "OpenAI", return_value=client) as constructor,
            ):
                self.assertIs(claim_runner.model_client(timeout), client)

            constructor.assert_called_once_with(
                api_key="local-model-key", timeout=timeout, max_retries=0
            )
        finally:
            claim_runner._CLIENT_CACHE.pop(timeout, None)


if __name__ == "__main__":
    unittest.main()
