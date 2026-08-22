from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import claim_runner
import invoice_lines
import synthetic_benchmark as sb


class SyntheticCatalogTests(unittest.TestCase):
    def test_catalog_covers_the_priority_failure_modes(self) -> None:
        catalog = sb.load_catalog()
        modes = {
            mode
            for scenario in catalog["cases"]
            for mode in scenario["failure_modes"]
        }

        self.assertGreaterEqual(len(catalog["cases"]), 12)
        self.assertTrue({
            "partial_coverage",
            "betterment",
            "composite_scope",
            "quantity_semantics",
            "evidence_allocation",
            "duplicate_reasoning",
            "contradictory_evidence",
            "noncontiguous_indices",
        } <= modes)

    def test_generated_archives_round_trip_through_production_parsers(self) -> None:
        catalog = sb.load_catalog()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "zips"
            paths = sb.build_archives(output)
            self.assertEqual(len(paths), len(catalog["cases"]))
            for scenario, archive_path in zip(catalog["cases"], paths):
                with tempfile.TemporaryDirectory() as extracted:
                    case_dir = sb.extract_archive(archive_path, Path(extracted))
                    expected = [line["index"] for line in scenario["invoice_lines"]]
                    self.assertEqual(claim_runner.invoice_indices(case_dir), expected)
                    parsed = invoice_lines.parse(case_dir)
                    self.assertEqual(list(parsed), expected)
                    self.assertEqual(
                        [parsed[index].description for index in expected],
                        [line["description"] for line in scenario["invoice_lines"]],
                    )

    def test_gold_labels_are_not_inside_model_visible_archives(self) -> None:
        for path in sb.build_archives():
            with zipfile.ZipFile(path) as archive:
                names = set(archive.namelist())
                self.assertEqual(
                    names,
                    {"policy.txt", "narrative.txt", "invoice.pdf", "SYNTHETIC_CASE.txt"},
                )
                self.assertFalse(any("gold" in name.lower() for name in names))
                self.assertFalse(any(name.endswith(".json") for name in names))

    def test_synthetic_outputs_cannot_enter_real_evidence_directories(self) -> None:
        for path in sb.FORBIDDEN_OUTPUT_ROOTS:
            with self.assertRaisesRegex(RuntimeError, "real evidence path"):
                sb.assert_isolated_output(path / "synthetic")


class SyntheticEvaluationTests(unittest.TestCase):
    @staticmethod
    def perfect_result(scenario: dict) -> dict:
        lines = []
        for source in scenario["invoice_lines"]:
            gold = source["gold"]
            low, central, _high = gold["fair_value"]
            baseline = gold.get("covered_baseline", [0, 0, 0])[1]
            confidence = min(0.5, gold.get("confidence_max", 1.0))
            lines.append({
                "index": source["index"],
                "coverage": gold["acceptable_coverage"][0],
                "related": gold["related"],
                "estimated_fair_gross": central,
                "conservative_fair_gross": low,
                "confidence": confidence,
                "quantity_semantics": gold["quantity_semantics"],
                "scope_components": [
                    f"component {number + 1}"
                    for number in range(gold.get("min_scope_components", 1))
                ],
                "betterment_applied": gold["betterment_applied"],
                "covered_baseline_gross": baseline,
                "charge_price": 0,
                "acceptance_limit": 0,
            })
        return {"analysis": {"lines": lines}}

    def test_perfect_predictions_pass_every_case(self) -> None:
        for scenario in sb.load_catalog()["cases"]:
            report = sb.evaluate_case(scenario, self.perfect_result(scenario))
            self.assertTrue(report["passed"], report)
            self.assertEqual(report["critical_failures"], [])

    def test_false_zero_is_a_critical_failure(self) -> None:
        scenario = sb.load_catalog()["cases"][0]
        result = self.perfect_result(scenario)
        line = next(item for item in result["analysis"]["lines"] if item["index"] == 2)
        line.update({
            "coverage": "excluded",
            "related": False,
            "estimated_fair_gross": 0,
            "conservative_fair_gross": 0,
        })

        report = sb.evaluate_case(scenario, result)

        self.assertFalse(report["passed"])
        self.assertTrue(any("false zero" in failure for failure in report["critical_failures"]))

    def test_aggregate_report_does_not_copy_gold_into_results(self) -> None:
        scenarios = sb.load_catalog()["cases"][:2]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for scenario in scenarios:
                path = directory / f"{scenario['id']}_{scenario['slug']}.json"
                path.write_text(json.dumps(self.perfect_result(scenario)))
            report = sb.evaluate_results(scenarios, results_dir=directory)

        self.assertEqual(report["cases_evaluated"], 2)
        self.assertEqual(report["cases_passed"], 2)
        self.assertEqual(report["critical_failures"], 0)


class SyntheticScheduleGuardTests(unittest.TestCase):
    def test_optional_work_stops_near_a_live_round(self) -> None:
        with mock.patch.object(sb, "seconds_to_next_round", return_value=90):
            with self.assertRaisesRegex(RuntimeError, "only 90s away"):
                sb.assert_idle_window(180)

    def test_optional_work_can_run_with_headroom(self) -> None:
        with mock.patch.object(sb, "seconds_to_next_round", return_value=600):
            sb.assert_idle_window(180)

    def test_schedule_check_failure_is_safe_by_default(self) -> None:
        with mock.patch.object(sb, "seconds_to_next_round", side_effect=OSError("offline")):
            with self.assertRaisesRegex(RuntimeError, "Could not verify"):
                sb.assert_idle_window(180)


if __name__ == "__main__":
    unittest.main()
