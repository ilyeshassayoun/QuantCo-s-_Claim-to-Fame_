"""Build and score isolated synthetic Claim-to-Fame regression cases.

Synthetic cases are deliberately kept outside ``cases/``, ``artifacts/``,
``ledger/``, and ``backtest_cache/``.  They are useful for testing parsing,
coverage reasoning, quantity semantics, bundles, betterment, and failure
handling, but their invented value ranges must never train the threshold or
opponent models.

Commands:

    python synthetic_benchmark.py build
    python synthetic_benchmark.py list
    python synthetic_benchmark.py run --all
    python synthetic_benchmark.py evaluate
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

import claim_runner
import field_analysis


ROOT = Path(__file__).resolve().parent
SUITE_ROOT = ROOT / "synthetic_cases"
CATALOG = SUITE_ROOT / "scenarios.json"
ARCHIVES = SUITE_ROOT / "zips"
RESULTS = SUITE_ROOT / "results"
FORBIDDEN_OUTPUT_ROOTS = (
    ROOT / "cases",
    ROOT / "artifacts",
    ROOT / "ledger",
    ROOT / "backtest_cache",
)


def _resolved(path: Path) -> Path:
    return path.expanduser().resolve()


def assert_isolated_output(path: Path) -> None:
    """Refuse to write synthetic data into any real-round evidence directory."""
    target = _resolved(path)
    for forbidden in FORBIDDEN_OUTPUT_ROOTS:
        root = _resolved(forbidden)
        if target == root or root in target.parents:
            raise RuntimeError(f"Synthetic output must not enter real evidence path {root}")


def load_catalog(path: Path = CATALOG) -> dict:
    catalog = json.loads(path.read_text(encoding="utf-8"))
    validate_catalog(catalog)
    return catalog


def validate_catalog(catalog: dict) -> None:
    if catalog.get("version") != 1:
        raise ValueError("Unsupported synthetic catalog version")
    cases = catalog.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Synthetic catalog must contain cases")
    ids: set[str] = set()
    slugs: set[str] = set()
    for scenario in cases:
        case_id = scenario.get("id", "")
        slug = scenario.get("slug", "")
        if not case_id.startswith("S") or not case_id[1:].isdigit():
            raise ValueError(f"Bad synthetic case id: {case_id!r}")
        if case_id in ids or slug in slugs:
            raise ValueError(f"Duplicate synthetic id or slug: {case_id}/{slug}")
        ids.add(case_id)
        slugs.add(slug)
        indices: set[int] = set()
        for line in scenario.get("invoice_lines", []):
            index = line.get("index")
            if not isinstance(index, int) or index < 1 or index in indices:
                raise ValueError(f"Bad or duplicate line index in {case_id}: {index!r}")
            indices.add(index)
            gold = line.get("gold", {})
            fair = gold.get("fair_value")
            if not isinstance(fair, list) or len(fair) != 3:
                raise ValueError(f"Missing [low, central, high] fair value in {case_id}/{index}")
            if any(not isinstance(value, (int, float)) or value < 0 for value in fair):
                raise ValueError(f"Negative/non-numeric fair value in {case_id}/{index}")
            if fair != sorted(fair):
                raise ValueError(f"Unordered fair value in {case_id}/{index}")
            coverage = set(gold.get("acceptable_coverage", []))
            if not coverage or not coverage <= {"covered", "excluded", "uncertain"}:
                raise ValueError(f"Bad coverage labels in {case_id}/{index}")


def archive_name(scenario: dict) -> str:
    return f"{scenario['id']}_{scenario['slug']}.zip"


def _invoice_pdf(scenario: dict) -> bytes:
    """Create a small invoice whose coordinates exercise the production parser."""
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((40, 65), "SYNTHETIC CLAIM INVOICE", fontsize=14)
    page.insert_text((40, 90), scenario["title"], fontsize=10)
    page.insert_text((50, 225), "POS", fontsize=8)
    page.insert_text((90, 225), "DESCRIPTION", fontsize=8)
    page.insert_text((470, 225), "QTY", fontsize=8)
    page.insert_text((515, 225), "UNIT", fontsize=8)
    y = 265
    for line in scenario["invoice_lines"]:
        quantity = line.get("quantity")
        quantity_text = "" if quantity is None else f"{quantity:g}"
        page.insert_text((50, y), str(line["index"]), fontsize=8)
        page.insert_text((90, y), line["description"], fontsize=8)
        page.insert_text((470, y), quantity_text, fontsize=8)
        page.insert_text((515, y), line.get("unit", ""), fontsize=8)
        y += 28
    document.set_metadata({})
    payload = document.tobytes(
        garbage=4,
        deflate=True,
        no_new_id=True,
        preserve_metadata=False,
        reproducible=True,
    )
    document.close()
    return payload


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    return info


def build_archives(output_dir: Path = ARCHIVES, catalog_path: Path = CATALOG) -> list[Path]:
    """Regenerate every ZIP from the reviewed source catalog."""
    assert_isolated_output(output_dir)
    catalog = load_catalog(catalog_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    built: list[Path] = []
    for scenario in catalog["cases"]:
        name = archive_name(scenario)
        path = output_dir / name
        members = {
            "policy.txt": scenario["policy_text"].strip() + "\n",
            "narrative.txt": scenario["narrative"].strip() + "\n",
            "invoice.pdf": _invoice_pdf(scenario),
            "SYNTHETIC_CASE.txt": (
                "This archive is an adversarial regression fixture. "
                "It is not a completed game and contains no threshold truth.\n"
            ),
        }
        with zipfile.ZipFile(path, "w") as archive:
            for member_name, content in members.items():
                data = content.encode("utf-8") if isinstance(content, str) else content
                archive.writestr(_zip_info(member_name), data)
        built.append(path)
    return built


def _safe_archive_members(names: list[str]) -> None:
    for name in names:
        normalized = name.replace("\\", "/")
        if normalized.startswith("/") or ".." in Path(normalized).parts:
            raise RuntimeError(f"Unsafe synthetic archive member: {name}")


def extract_archive(path: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        _safe_archive_members(archive.namelist())
        archive.extractall(destination)
    return destination


def select_cases(catalog: dict, requested: list[str] | None = None) -> list[dict]:
    if not requested:
        return list(catalog["cases"])
    wanted = {value.upper() for value in requested}
    selected = [
        scenario for scenario in catalog["cases"]
        if scenario["id"].upper() in wanted or scenario["slug"].upper() in wanted
    ]
    found = {scenario["id"].upper() for scenario in selected} | {
        scenario["slug"].upper() for scenario in selected
    }
    missing = sorted(value for value in wanted if value not in found)
    if missing:
        raise ValueError(f"Unknown synthetic cases: {', '.join(missing)}")
    return selected


def seconds_to_next_round() -> float | None:
    now = datetime.now(timezone.utc)
    future = []
    for game in claim_runner.list_games():
        if int(game["id"]) == 0:
            continue
        start = claim_runner.parse_start(game["start_time"])
        seconds = (start - now).total_seconds()
        if seconds > 0:
            future.append(seconds)
    return min(future) if future else None


def assert_idle_window(minimum_seconds: float, ignore_schedule: bool = False) -> None:
    """Never start optional model work when the next real round is too close."""
    if ignore_schedule:
        return
    try:
        remaining = seconds_to_next_round()
    except Exception as exc:  # noqa: BLE001 - inability to prove safety means stop
        raise RuntimeError(
            "Could not verify the live schedule; refusing optional synthetic model work. "
            "Use --ignore-schedule only when no live round can occur."
        ) from exc
    if remaining is not None and remaining < minimum_seconds:
        raise RuntimeError(
            f"Next live round is only {remaining:.0f}s away; synthetic run requires "
            f"at least {minimum_seconds:.0f}s of headroom"
        )


def _benchmark_prompt(case_dir: Path, printed: list[int]) -> str:
    text = claim_runner.text_context(case_dir)
    # The completed-round retrieval corpus remains real-only. It may help the
    # estimator, but the synthetic case and labels never enter that corpus.
    try:
        next_game = max(field_analysis.available_games(), default=0) + 1
        retrieved = claim_runner.historical_retrieval.historical_context(
            next_game,
            case_dir,
            cache_root=field_analysis.CACHE,
            cases_root=claim_runner.CASES,
        )
        if retrieved:
            text += "\n\n" + retrieved
    except Exception:
        pass
    text += (
        f"\n\nThe invoices print these line numbers: {printed}. "
        "Return exactly one decision per printed line and no others. "
        "This is an offline regression case: assess it exactly like a live case."
    )
    return text


def run_case(
    scenario: dict,
    archive_path: Path,
    *,
    output_dir: Path = RESULTS,
    timeout: float = 90.0,
) -> Path:
    """Run one model-only benchmark without touching production artifacts."""
    assert_isolated_output(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="c2f-synthetic-") as temporary:
        case_dir = extract_archive(archive_path, Path(temporary))
        printed = claim_runner.invoice_indices(case_dir)
        expected = [line["index"] for line in scenario["invoice_lines"]]
        if printed != expected:
            raise RuntimeError(
                f"{scenario['id']} parser mismatch before model call: {printed} != {expected}"
            )
        client = claim_runner.model_client(timeout)
        response = client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-5-mini"),
            instructions=claim_runner.INSTRUCTIONS,
            input=_benchmark_prompt(case_dir, printed),
            text={
                "format": {
                    "type": "json_schema",
                    "name": "synthetic_case_analysis",
                    "strict": True,
                    "schema": claim_runner.strict_case_schema(),
                }
            },
            reasoning={"effort": os.getenv("OPENAI_EFFORT", "low")},
            max_output_tokens=5000,
            store=False,
        )
        analysis = claim_runner.CaseAnalysis.model_validate_json(response.output_text)
        # Price only with the frozen local fallback here. The benchmark's primary
        # purpose is estimator reasoning; invented gold values never fit a model.
        claim_runner.price_lines(analysis)
    result = {
        "suite_version": 1,
        "case_id": scenario["id"],
        "slug": scenario["slug"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": os.getenv("OPENAI_MODEL", "gpt-5-mini"),
        "analysis": analysis.model_dump(mode="json"),
    }
    path = output_dir / f"{scenario['id']}_{scenario['slug']}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


def _analysis_lines(result: dict) -> dict[int, dict]:
    analysis = result.get("analysis", result)
    return {int(line["index"]): line for line in analysis.get("lines", [])}


def evaluate_case(scenario: dict, result: dict) -> dict:
    """Compare one prediction with its reviewed qualitative/value-range labels."""
    predicted = _analysis_lines(result)
    expected_indices = {line["index"] for line in scenario["invoice_lines"]}
    checks: list[dict] = []
    critical_failures: list[str] = []

    def check(index: int, name: str, passed: bool, detail: str = "") -> None:
        checks.append({"index": index, "check": name, "passed": bool(passed), "detail": detail})

    missing = sorted(expected_indices - set(predicted))
    invented = sorted(set(predicted) - expected_indices)
    for index in missing:
        critical_failures.append(f"line {index}: missing prediction")
    for index in invented:
        critical_failures.append(f"line {index}: invented prediction")

    for source in scenario["invoice_lines"]:
        index = source["index"]
        gold = source["gold"]
        line = predicted.get(index)
        if line is None:
            continue
        coverage_ok = line.get("coverage") in gold["acceptable_coverage"]
        check(index, "coverage", coverage_ok, str(line.get("coverage")))
        related_ok = bool(line.get("related")) == bool(gold["related"])
        check(index, "related", related_ok, str(line.get("related")))
        quantity_ok = line.get("quantity_semantics") == gold["quantity_semantics"]
        check(index, "quantity_semantics", quantity_ok, str(line.get("quantity_semantics")))
        betterment_ok = bool(line.get("betterment_applied")) == bool(gold["betterment_applied"])
        check(index, "betterment", betterment_ok, str(line.get("betterment_applied")))
        scope_count = len(line.get("scope_components") or [])
        scope_ok = scope_count >= int(gold.get("min_scope_components", 1))
        check(index, "scope_components", scope_ok, f"count={scope_count}")

        low, _central, high = gold["fair_value"]
        estimate = float(line.get("estimated_fair_gross", 0.0))
        value_ok = low <= estimate <= high
        check(index, "fair_value_interval", value_ok, f"estimate={estimate:.2f}, expected={low:.2f}..{high:.2f}")
        if high > 0 and (
            estimate <= 0 or line.get("coverage") == "excluded" or not line.get("related")
        ):
            critical_failures.append(f"line {index}: false zero on positive covered value")
        if high == 0 and estimate > 0 and line.get("coverage") != "excluded":
            critical_failures.append(f"line {index}: positive value on excluded/duplicate scope")

        if "covered_baseline" in gold:
            base_low, _base_central, base_high = gold["covered_baseline"]
            baseline = float(line.get("covered_baseline_gross", 0.0))
            baseline_ok = base_low <= baseline <= base_high
            check(
                index,
                "covered_baseline",
                baseline_ok,
                f"baseline={baseline:.2f}, expected={base_low:.2f}..{base_high:.2f}",
            )
        if "confidence_max" in gold:
            confidence = float(line.get("confidence", 1.0))
            confidence_ok = confidence <= float(gold["confidence_max"])
            check(index, "confidence_ceiling", confidence_ok, f"confidence={confidence:.2f}")

    by_name: dict[str, list[bool]] = {}
    for item in checks:
        by_name.setdefault(item["check"], []).append(item["passed"])
    rates = {
        name: sum(values) / len(values)
        for name, values in sorted(by_name.items())
        if values
    }
    passed = (
        not critical_failures
        and rates.get("coverage", 0.0) >= 0.95
        and rates.get("related", 0.0) >= 0.95
        and rates.get("quantity_semantics", 0.0) >= 0.90
        and rates.get("betterment", 0.0) >= 0.95
        and rates.get("fair_value_interval", 0.0) >= 0.70
    )
    return {
        "case_id": scenario["id"],
        "title": scenario["title"],
        "passed": passed,
        "rates": rates,
        "critical_failures": critical_failures,
        "checks": checks,
    }


def evaluate_results(
    scenarios: list[dict],
    *,
    results_dir: Path = RESULTS,
) -> dict:
    reports = []
    missing = []
    for scenario in scenarios:
        path = results_dir / f"{scenario['id']}_{scenario['slug']}.json"
        if not path.exists():
            missing.append(scenario["id"])
            continue
        reports.append(evaluate_case(scenario, json.loads(path.read_text(encoding="utf-8"))))
    all_rates: dict[str, list[float]] = {}
    for report in reports:
        for name, rate in report["rates"].items():
            all_rates.setdefault(name, []).append(rate)
    return {
        "suite_version": 1,
        "cases_evaluated": len(reports),
        "cases_passed": sum(report["passed"] for report in reports),
        "missing_results": missing,
        "macro_rates": {
            name: sum(values) / len(values) for name, values in sorted(all_rates.items())
        },
        "critical_failures": sum(len(report["critical_failures"]) for report in reports),
        "cases": reports,
    }


def render_report(report: dict) -> str:
    lines = [
        f"synthetic benchmark: {report['cases_passed']}/{report['cases_evaluated']} cases passed",
        f"critical failures: {report['critical_failures']}",
    ]
    if report["missing_results"]:
        lines.append("missing results: " + ", ".join(report["missing_results"]))
    for name, rate in report["macro_rates"].items():
        lines.append(f"  {name:<24} {rate:>6.1%}")
    for case in report["cases"]:
        mark = "PASS" if case["passed"] else "FAIL"
        lines.append(f"  {case['case_id']} {mark}: {case['title']}")
        for failure in case["critical_failures"]:
            lines.append(f"    CRITICAL {failure}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="regenerate isolated synthetic ZIP fixtures")
    build.add_argument("--output-dir", type=Path, default=ARCHIVES)
    sub.add_parser("list", help="list scenarios and covered failure modes")
    run = sub.add_parser("run", help="run model analysis without submitting or training")
    run.add_argument("cases", nargs="*", help="case IDs or slugs")
    run.add_argument("--all", action="store_true")
    run.add_argument("--timeout", type=float, default=90.0)
    run.add_argument("--min-round-gap-seconds", type=float, default=180.0)
    run.add_argument("--ignore-schedule", action="store_true")
    evaluate = sub.add_parser("evaluate", help="score saved model results against gold labels")
    evaluate.add_argument("cases", nargs="*", help="case IDs or slugs")
    args = parser.parse_args()

    catalog = load_catalog()
    if args.command == "build":
        paths = build_archives(args.output_dir)
        print(f"built {len(paths)} synthetic archives in {args.output_dir}")
    elif args.command == "list":
        for scenario in catalog["cases"]:
            modes = ", ".join(scenario["failure_modes"])
            print(f"{scenario['id']}  {scenario['slug']:<30} {modes}")
    elif args.command == "run":
        if not args.all and not args.cases:
            parser.error("run requires case IDs/slugs or --all")
        selected = select_cases(catalog, None if args.all else args.cases)
        paths = {path.name: path for path in build_archives()}
        for scenario in selected:
            assert_idle_window(args.min_round_gap_seconds, args.ignore_schedule)
            path = run_case(
                scenario,
                paths[archive_name(scenario)],
                timeout=args.timeout,
            )
            print(f"saved {scenario['id']} result to {path}")
    elif args.command == "evaluate":
        selected = select_cases(catalog, args.cases or None)
        report = evaluate_results(selected)
        print(render_report(report))
        if report["missing_results"] or report["cases_passed"] < report["cases_evaluated"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
