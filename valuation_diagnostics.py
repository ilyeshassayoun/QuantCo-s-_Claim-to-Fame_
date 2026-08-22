"""Offline diagnostics for interval-censored completed-game valuations.

This script reads only local case files, saved analyses/submissions, and cached
public transactions.  It never fetches a game, extracts a new case, calls a
model, or submits a payload.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics as st
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import availability
import backtest
import categories
import field_analysis as fa
import invoice_lines
import simulate
from counterfactual import CAP_FLOOR
from threshold_model import INF

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
LEDGER = ROOT / "ledger"
_cache_path = Path(backtest.CACHE)
BACKTEST_CACHE = _cache_path if _cache_path.is_absolute() else ROOT / _cache_path
_cases_setting = os.getenv("CASES_DIR", "").strip()
CASES = Path(_cases_setting).expanduser() if _cases_setting else ROOT / "cases"


@dataclass(frozen=True)
class SavedAnalysis:
    lines: dict[int, dict[str, Any]]
    source: str | None
    allow_scalar_fallback: bool


@dataclass(frozen=True)
class SavedSubmission:
    lines: dict[int, dict[str, Any]]
    source: str
    stage: str


@dataclass(frozen=True)
class DiagnosticRow:
    game_id: int
    line_index: int
    description: str
    quantity: float | None
    unit: str
    estimate: float | None
    final_charge: float | None
    acceptance_limit: float | None
    threshold_lower: float | None
    threshold_upper: float | None
    position: str
    min_absolute_error: float | None
    min_relative_error: float | None
    min_log_error: float | None
    coverage: str
    related: bool | None
    confidence: float | None
    category: str
    settled_net_impact: float
    estimate_source: str
    charge_source: str
    limit_source: str


class MissingOfflineData(RuntimeError):
    pass


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def _relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _submission_time(record: Mapping[str, Any], path: Path) -> float:
    raw = record.get("submitted_at")
    if isinstance(raw, str):
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return path.stat().st_mtime


def load_submissions() -> dict[int, SavedSubmission]:
    """Load the last locally recorded successful payload for each game."""
    selected: dict[int, tuple[float, int, SavedSubmission]] = {}
    for root_priority, directory in enumerate((ARTIFACTS, LEDGER)):
        for game_id, stages in availability.records(directory).items():
            for stage, record in stages.items():
                path = directory / f"game_{game_id:02d}_submitted_{stage}.json"
                payload = record.get("payload") if isinstance(record, dict) else None
                if not isinstance(payload, list):
                    _warn(f"ignoring malformed submission payload in {_relative_path(path)}")
                    continue
                lines = {
                    int(item["index"]): item
                    for item in payload
                    if isinstance(item, dict) and isinstance(item.get("index"), int)
                }
                candidate = SavedSubmission(
                    lines=lines,
                    source=_relative_path(path),
                    stage=stage,
                )
                rank = (_submission_time(record, path), root_priority)
                previous = selected.get(game_id)
                if previous is None or rank > previous[:2]:
                    selected[game_id] = (*rank, candidate)
    return {game_id: value[2] for game_id, value in selected.items()}


def _analysis_candidates(
    game_id: int,
) -> list[tuple[dict[int, dict[str, Any]], Path, int, int]]:
    """Load every local snapshot without revalidating or mutating its values."""
    suffixes = (
        "analysis",
        "analysis_prelim",
        "analysis_refined",
        "analysis_reviewed",
        "analysis_coverage_review",
        "analysis_fast",
    )
    candidates = []
    for suffix_priority, suffix in enumerate(suffixes):
        for root_priority, directory in enumerate((LEDGER, ARTIFACTS)):
            path = directory / f"game_{game_id:02d}_{suffix}.json"
            if not path.exists():
                continue
            try:
                blob = json.loads(path.read_text(encoding="utf-8"))
                raw_lines = blob.get("lines") if isinstance(blob, dict) else None
                if not isinstance(raw_lines, list):
                    raise ValueError("missing lines list")
                lines = {
                    int(line["index"]): line
                    for line in raw_lines
                    if isinstance(line, dict) and isinstance(line.get("index"), int)
                }
                candidates.append(
                    (lines, path, suffix_priority, root_priority)
                )
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                _warn(f"could not read {_relative_path(path)}: {exc}")
    return candidates


def _payload_mismatch_count(
    lines: Mapping[int, Mapping[str, Any]], submission: SavedSubmission
) -> tuple[int, int]:
    mismatches = checks = 0
    for line_index, item in submission.lines.items():
        candidate = lines.get(line_index, {})
        for field in ("charge_price", "acceptance_limit"):
            expected = _number(item.get(field))
            if expected is None:
                continue
            checks += 1
            actual = _number(candidate.get(field))
            if actual is None or not math.isclose(actual, expected, abs_tol=0.01):
                mismatches += 1
    return mismatches, checks


def _public_mismatch_count(
    lines: Mapping[int, Mapping[str, Any]],
    facts: Mapping[int, fa.LineFacts],
    transactions: list[dict],
) -> tuple[int, int]:
    mismatches = checks = 0
    for line_index, fact in facts.items():
        candidate = lines.get(line_index, {})
        exact_charge, _ = _public_charge(transactions, line_index)
        if exact_charge is not None:
            checks += 1
            saved_charge = _number(candidate.get("charge_price"))
            if saved_charge is None or not math.isclose(
                saved_charge, exact_charge, abs_tol=0.01
            ):
                mismatches += 1
        saved_limit = _number(candidate.get("acceptance_limit"))
        if saved_limit is not None:
            checks += 1
            if not _limit_is_plausible(saved_limit, fact):
                mismatches += 1
    return mismatches, checks


def load_analysis(
    game_id: int,
    submission: SavedSubmission | None,
    facts: Mapping[int, fa.LineFacts],
    transactions: list[dict],
) -> SavedAnalysis:
    """Choose the snapshot best supported by the final-decision evidence."""
    candidates = _analysis_candidates(game_id)
    if not candidates:
        return SavedAnalysis(lines={}, source=None, allow_scalar_fallback=submission is None)

    # Insurance/retrieval payloads are not model-valued snapshots. Attaching a
    # later or failed analysis to them would fabricate the estimate that drove
    # the final decision.
    if submission and submission.stage in {"insurance", "retrieval"}:
        return SavedAnalysis(
            lines={},
            source="unavailable (final payload was not model-valued)",
            allow_scalar_fallback=False,
        )

    ranked = []
    for lines, path, suffix_priority, root_priority in candidates:
        if submission:
            mismatches, checks = _payload_mismatch_count(lines, submission)
        else:
            mismatches, checks = _public_mismatch_count(lines, facts, transactions)
        ranked.append(
            (
                mismatches,
                -checks,
                suffix_priority,
                root_priority,
                lines,
                path,
                checks,
            )
        )
    best = min(ranked, key=lambda item: item[:4])
    mismatches, _negative_checks, _, _, lines, path, checks = best

    if submission and (checks == 0 or mismatches > 0):
        return SavedAnalysis(
            lines={},
            source="unavailable (no analysis matches the exact final payload)",
            allow_scalar_fallback=False,
        )

    if submission:
        qualifier = "matches exact submitted payload"
        allow_scalar_fallback = False
    elif checks:
        qualifier = f"best local snapshot; {mismatches}/{checks} public decision checks mismatch"
        allow_scalar_fallback = True
    else:
        qualifier = "local snapshot; no final-decision match evidence"
        allow_scalar_fallback = True
    return SavedAnalysis(
        lines=lines,
        source=f"{_relative_path(path)} ({qualifier})",
        allow_scalar_fallback=allow_scalar_fallback,
    )


def load_cached_estimates(game_id: int) -> tuple[dict[int, float], str | None]:
    """Scalar last resort; unlike backtest.estimates(), this cannot call a model."""
    path = BACKTEST_CACHE / f"est_{game_id:02d}.json"
    if not path.exists():
        return {}, None
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
        values = {
            int(index): float(value)
            for index, value in blob.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        return values, _relative_path(path)
    except (OSError, ValueError, json.JSONDecodeError, AttributeError) as exc:
        _warn(f"could not read {_relative_path(path)}: {exc}")
        return {}, None


def _public_charge(rows: list[dict], line_index: int) -> tuple[float | None, str]:
    """Recover our charge only where public settlements prove it exactly."""
    issued = [
        row
        for row in rows
        if row.get("issuer") == fa.US and row.get("line_item_index") == line_index
    ]
    if not issued:
        return None, "unavailable (no issuer rows)"
    top = max((_number(row.get("amount")) or 0.0) for row in issued)
    if top == 0:
        if any(bool(row.get("accepted")) for row in issued):
            return 0.0, "exact public reconstruction"
        return None, "unavailable (all receipts rejected at zero)"
    if any(not row.get("accepted") and (_number(row.get("amount")) or 0.0) > 0 for row in issued):
        return top, "exact public reconstruction"
    if top < CAP_FLOOR:
        return top, "exact public reconstruction"
    return None, "unavailable (receipt may be cap-censored)"


def _charge_is_plausible(value: float, rows: list[dict], line_index: int) -> bool:
    issued = [
        row
        for row in rows
        if row.get("issuer") == fa.US and row.get("line_item_index") == line_index
    ]
    top = max(((_number(row.get("amount")) or 0.0) for row in issued), default=0.0)
    if value < top:
        return False
    if top == 0 and any(bool(row.get("accepted")) for row in issued):
        return value == 0
    return True


def _limit_is_plausible(value: float, fact: fa.LineFacts | None) -> bool:
    if fact is None:
        return True
    lower, upper = fa.limit_bracket(fact, fa.US)
    return value >= lower and (upper == INF or value < upper)


def _decision_values(
    line_index: int,
    analysis_line: Mapping[str, Any],
    submission: SavedSubmission | None,
    fact: fa.LineFacts | None,
    rows: list[dict],
    analysis_source: str,
) -> tuple[float | None, float | None, str, str]:
    if submission and line_index in submission.lines:
        item = submission.lines[line_index]
        charge = _number(item.get("charge_price"))
        limit = _number(item.get("acceptance_limit"))
        source = f"exact submitted payload: {submission.source}"
        return charge, limit, source, source

    public_charge, public_source = _public_charge(rows, line_index)
    saved_charge = _number(analysis_line.get("charge_price"))
    saved_limit = _number(analysis_line.get("acceptance_limit"))

    if public_charge is not None:
        charge, charge_source = public_charge, public_source
    elif saved_charge is not None and _charge_is_plausible(saved_charge, rows, line_index):
        charge = saved_charge
        charge_source = f"saved analysis fallback (not verified final): {analysis_source}"
    else:
        charge = None
        charge_source = public_source
        if saved_charge is not None:
            charge_source += "; saved analysis conflicts with public rows"

    if saved_limit is not None and _limit_is_plausible(saved_limit, fact):
        limit = saved_limit
        limit_source = f"saved analysis fallback (not verified final): {analysis_source}"
    else:
        limit = None
        limit_source = "unavailable (no exact submitted payload)"
        if saved_limit is not None:
            limit_source += "; saved analysis conflicts with public bracket"
    return charge, limit, charge_source, limit_source


def _error_metrics(
    estimate: float | None, fact: fa.LineFacts | None
) -> tuple[str, float | None, float | None, float | None]:
    if estimate is None or fact is None:
        return "unavailable", None, None, None
    lower, upper = fact.t_lo, fact.t_hi
    if upper != INF and upper <= lower:
        return "invalid interval", None, None, None

    boundary: float | None = None
    if estimate < lower:
        position = "below"
        boundary = lower
        absolute = lower - estimate
    elif upper != INF and estimate >= upper:
        position = "above"
        boundary = upper
        absolute = estimate - upper
    else:
        position = "inside"
        absolute = 0.0

    if position == "inside":
        relative = 0.0 if estimate > 0 else None
        log_error = 0.0 if estimate > 0 else None
    elif boundary is not None and boundary > 0:
        relative = absolute / boundary
        log_error = abs(math.log(estimate / boundary)) if estimate > 0 else None
    else:
        relative = None
        log_error = None
    return position, absolute, relative, log_error


def diagnose_game(
    game_id: int, submissions: Mapping[int, SavedSubmission]
) -> list[DiagnosticRow]:
    field_path = fa.CACHE / f"field_{game_id:02d}.json"
    if not field_path.exists():
        raise MissingOfflineData(
            f"game {game_id}: no cached completed-game field artifact; not fetched"
        )
    names, transactions = fa.load_field(game_id)
    facts = fa.line_facts(game_id, names, transactions)
    impacts = simulate.settled_score_by_line(transactions, team=fa.US)

    case_dir = CASES / f"case_{game_id:02d}"
    invoice: dict[int, invoice_lines.InvoiceLine] = {}
    if case_dir.exists():
        try:
            invoice = invoice_lines.parse(case_dir)
        except Exception as exc:
            _warn(f"game {game_id}: could not parse local invoices: {exc}")
    else:
        _warn(f"game {game_id}: local case directory is unavailable: {case_dir}")

    submission = submissions.get(game_id)
    analysis = load_analysis(game_id, submission, facts, transactions)
    cached_estimates, cache_source = load_cached_estimates(game_id)
    indices = sorted(set(facts) | set(invoice))
    if not indices:
        raise MissingOfflineData(f"game {game_id}: cached field has no invoice lines")

    extras = sorted(set(analysis.lines) - set(indices))
    if extras:
        _warn(
            f"game {game_id}: ignoring analysis-only line indices {extras}; "
            "they are absent from the invoice/public field"
        )

    output: list[DiagnosticRow] = []
    for line_index in indices:
        item = invoice.get(line_index)
        analysis_line = analysis.lines.get(line_index, {})
        estimate = _number(analysis_line.get("estimated_fair_gross"))
        if estimate is not None:
            estimate_source = analysis.source or "saved analysis"
        elif analysis.allow_scalar_fallback:
            estimate = cached_estimates.get(line_index)
            estimate_source = cache_source or "unavailable"
        else:
            estimate_source = analysis.source or "unavailable"

        fact = facts.get(line_index)
        position, absolute, relative, log_error = _error_metrics(estimate, fact)
        analysis_source = analysis.source or "unavailable"
        charge, limit, charge_source, limit_source = _decision_values(
            line_index,
            analysis_line,
            submission,
            fact,
            transactions,
            analysis_source,
        )
        description = item.description if item else ""
        coverage = analysis_line.get("coverage")
        confidence = _number(analysis_line.get("confidence"))
        related_raw = analysis_line.get("related")
        related = related_raw if isinstance(related_raw, bool) else None
        output.append(
            DiagnosticRow(
                game_id=game_id,
                line_index=line_index,
                description=description or "unavailable",
                quantity=item.quantity if item else None,
                unit=item.unit if item else "",
                estimate=estimate,
                final_charge=charge,
                acceptance_limit=limit,
                threshold_lower=fact.t_lo if fact else None,
                threshold_upper=fact.t_hi if fact else None,
                position=position,
                min_absolute_error=absolute,
                min_relative_error=relative,
                min_log_error=log_error,
                coverage=coverage if isinstance(coverage, str) else "unknown",
                related=related,
                confidence=confidence,
                category=categories.classify(description) if description else "unknown",
                settled_net_impact=float(impacts.get(line_index, 0.0)),
                estimate_source=estimate_source,
                charge_source=charge_source,
                limit_source=limit_source,
            )
        )
    return output


def _fmt(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "unavailable"
    if value == INF:
        return "+inf"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def _fmt_quantity(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:g}"


def _fmt_bool(value: bool | None) -> str:
    return "unavailable" if value is None else str(value).lower()


def _threshold_interval(row: DiagnosticRow) -> str:
    if row.threshold_lower is None or row.threshold_upper is None:
        return "unavailable"
    return f"[{_fmt(row.threshold_lower)}, {_fmt(row.threshold_upper)})"


def _print_table(title: str, headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> None:
    print(f"\n{title}")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)


def report_details(rows: list[DiagnosticRow]) -> None:
    headers = (
        "game",
        "line",
        "description",
        "quantity",
        "unit",
        "estimated_fair_gross",
        "final_charge",
        "acceptance_limit",
        "threshold_lower",
        "threshold_upper",
        "threshold_interval",
        "estimate_position",
        "min_abs_error_lb",
        "min_relative_abs_error_lb",
        "min_abs_log_error_lb",
        "coverage",
        "related",
        "confidence",
        "category",
        "settled_net_impact",
        "estimate_source",
        "charge_source",
        "limit_source",
    )
    values = (
        (
            row.game_id,
            row.line_index,
            row.description,
            _fmt_quantity(row.quantity),
            row.unit or "unavailable",
            _fmt(row.estimate),
            _fmt(row.final_charge),
            _fmt(row.acceptance_limit),
            _fmt(row.threshold_lower),
            _fmt(row.threshold_upper),
            _threshold_interval(row),
            row.position,
            _fmt(row.min_absolute_error),
            _fmt(row.min_relative_error),
            _fmt(row.min_log_error),
            row.coverage,
            _fmt_bool(row.related),
            _fmt(row.confidence),
            row.category,
            _fmt(row.settled_net_impact, signed=True),
            row.estimate_source,
            row.charge_source,
            row.limit_source,
        )
        for row in rows
    )
    _print_table("Per-line valuation diagnostics", headers, values)


def report_impact_ranking(rows: list[DiagnosticRow]) -> None:
    ranked = sorted(
        rows,
        key=lambda row: (-abs(row.settled_net_impact), row.game_id, row.line_index),
    )
    values = (
        (
            rank,
            row.game_id,
            row.line_index,
            _fmt(abs(row.settled_net_impact)),
            _fmt(row.settled_net_impact, signed=True),
            row.position,
            _fmt(row.min_absolute_error),
            row.category,
            row.description,
        )
        for rank, row in enumerate(ranked, 1)
    )
    _print_table(
        "Lines ranked by absolute settled economic impact (not regret)",
        (
            "rank",
            "game",
            "line",
            "absolute_impact",
            "settled_net_impact",
            "estimate_position",
            "min_abs_error_lb",
            "category",
            "description",
        ),
        values,
    )


def _summary_rows(
    rows: list[DiagnosticRow], key: Callable[[DiagnosticRow], str]
) -> list[tuple[Any, ...]]:
    grouped: dict[str, list[DiagnosticRow]] = defaultdict(list)
    for row in rows:
        grouped[key(row)].append(row)
    output = []
    for group in sorted(grouped):
        members = grouped[group]
        errors = [
            row.min_absolute_error
            for row in members
            if row.min_absolute_error is not None
        ]
        output.append(
            (
                group,
                len(members),
                sum(row.position == "below" for row in members),
                sum(row.position == "inside" for row in members),
                sum(row.position == "above" for row in members),
                len(errors),
                _fmt(sum(errors) if errors else None),
                _fmt(st.median(errors) if errors else None),
                _fmt(sum(row.settled_net_impact for row in members), signed=True),
                _fmt(sum(abs(row.settled_net_impact) for row in members)),
            )
        )
    return output


def report_summary(
    title: str, rows: list[DiagnosticRow], key: Callable[[DiagnosticRow], str]
) -> None:
    _print_table(
        title,
        (
            "group",
            "lines",
            "below",
            "inside",
            "above",
            "error_values",
            "total_min_abs_error_lb",
            "median_min_abs_error_lb",
            "settled_net_impact",
            "absolute_settled_impact",
        ),
        _summary_rows(rows, key),
    )


def _direction(row: DiagnosticRow) -> str:
    return {
        "below": "underestimation",
        "inside": "inside / interval-compatible",
        "above": "overestimation",
    }.get(row.position, row.position)


def report(rows: list[DiagnosticRow]) -> None:
    print("Offline valuation diagnostics")
    print("  Threshold evidence is censored and shown as [lower, upper); +inf is unbounded.")
    print("  'Inside' means compatible with the interval, not known accurate.")
    print(
        "  Error fields are minimum implied lower bounds; at a strict upper endpoint "
        "they are infima. No midpoint is used."
    )
    print(
        "  Settled net impact is exact public line-score attribution. Exact line-level "
        "regret is unavailable because thresholds and opponent limits remain censored."
    )
    print(
        "  Charge/limit values use exact submitted payloads when present. Saved-analysis "
        "fallbacks are explicitly marked and are not proof of what landed."
    )
    report_details(rows)
    report_impact_ranking(rows)
    report_summary("Summary by game", rows, lambda row: f"{row.game_id:02d}")
    report_summary("Summary by category", rows, lambda row: row.category)
    report_summary("Summary by estimate direction", rows, _direction)
    report_summary("Summary by coverage status", rows, lambda row: row.coverage)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose saved completed-game valuations without network or model calls."
    )
    parser.add_argument("games", nargs="+", type=int, help="completed game ids")
    args = parser.parse_args(argv)
    if any(game_id <= 0 for game_id in args.games):
        parser.error("game ids must be positive integers")
    args.games = sorted(set(args.games))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    submissions = load_submissions()
    rows: list[DiagnosticRow] = []
    failures = []
    for game_id in args.games:
        try:
            rows.extend(diagnose_game(game_id, submissions))
        except MissingOfflineData as exc:
            failures.append(str(exc))
            _warn(str(exc))
    if not rows:
        print("No requested game could be diagnosed from local offline data.", file=sys.stderr)
        return 1
    report(rows)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
