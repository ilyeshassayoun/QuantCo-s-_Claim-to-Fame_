"""Retrieve comparable completed invoice lines for live claim estimation.

The public outcome never reveals a clean point label for the hidden threshold;
it reveals a lower/upper bracket.  This module keeps that censoring explicit and
supplies only compact, unit-aware comparables to the model.  It performs no
network calls and safely returns an empty context when history is unavailable.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import categories
import field_analysis
import invoice_lines


STOPWORDS = {
    "a", "an", "and", "at", "for", "from", "in", "incl", "including",
    "into", "of", "on", "or", "the", "to", "with", "work", "standard",
    "affected", "cost", "costs", "service", "item", "pcs", "flat", "rate",
    # Betterment adjectives describe the uncovered increment, not a different
    # insured object. Removing them lets an upgraded replacement retrieve the
    # ordinary like-for-like baseline instead of becoming an unmatched zero.
    "premium", "designer", "upgraded", "upgrade", "larger", "newer", "luxury",
}

SYNONYMS = {
    "vehicle": "transport", "travel": "transport", "journey": "transport",
    "dryer": "dry", "drying": "dry", "dehumidifier": "dry",
    "disassembly": "dismantle", "dismantling": "dismantle",
    "assembly": "assemble", "installation": "install",
    "dispose": "disposal", "waste": "disposal",
    "labour": "labor", "worker": "labor", "hours": "hour", "hrs": "hour",
    "materials": "material", "tiles": "tile", "tiling": "tile",
    "moisture": "water", "flooded": "water", "leakage": "leak",
}

MAX_MATCHES_PER_LINE = 2
MAX_TOTAL_MATCHES = 16
MIN_SIMILARITY = 0.28
MAX_CONTEXT_CHARS = 5000


@dataclass(frozen=True)
class Comparable:
    game: int
    index: int
    description: str
    quantity: float | None
    unit: str
    category: str
    threshold_low: float
    threshold_high: float


@dataclass(frozen=True)
class HistoricalDecision:
    """A model-free two-sided decision with its supporting interval evidence."""

    charge: float
    limit: float
    threshold_low: float
    threshold_high: float
    match_count: int
    strongest_similarity: float


def tokens(text: str) -> set[str]:
    out: set[str] = set()
    for raw in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if raw in STOPWORDS or len(raw) < 2:
            continue
        word = SYNONYMS.get(raw, raw)
        if len(word) > 5 and word.endswith("s"):
            word = word[:-1]
        out.add(SYNONYMS.get(word, word))
    return out


def similarity(current: invoice_lines.InvoiceLine, old: Comparable) -> float:
    left, right = tokens(current.description), tokens(old.description)
    overlap = left & right
    if not overlap:
        return 0.0
    lexical = len(overlap) / len(left | right)
    # A bundle may contain a precise historical service plus additional scope.
    # Whole-line Jaccard penalises that useful containment too harshly, so retain
    # a bounded component signal without allowing one generic token to match.
    components = invoice_lines.decompose_scope(current.description)
    component_lexical = 0.0
    for component in components:
        part = tokens(component)
        if len(part & right) >= 2:
            component_lexical = max(component_lexical, len(part & right) / len(part | right))
    lexical = max(lexical, 0.85 * component_lexical)
    # A shared generic word such as "repair" must not turn two unrelated trades
    # into a comparable merely because their broad category and flat-rate unit
    # also match. Exact short labels (for example "Vehicle costs") still have a
    # lexical score of 1 and pass this gate.
    if lexical < 0.12:
        return 0.0
    score = 0.65 * lexical
    if categories.classify(current.description) == old.category:
        score += 0.20
    current_kind = categories.quantity_kind(current.unit)
    old_kind = categories.quantity_kind(old.unit)
    if current_kind == old_kind and current_kind != "unknown":
        score += 0.10
    if current.quantity and old.quantity and current.quantity > 0 and old.quantity > 0:
        score += 0.05 * math.exp(-abs(math.log(current.quantity / old.quantity)))
    return score


def rank_matches(
    current: invoice_lines.InvoiceLine,
    history: list[Comparable],
    limit: int = MAX_MATCHES_PER_LINE,
    case_scores: dict[int, float] | None = None,
) -> list[tuple[float, Comparable]]:
    case_scores = case_scores or {}
    ranked = []
    for old in history:
        line_score = similarity(current, old)
        if line_score < MIN_SIMILARITY:
            continue
        # Repeated or near-repeated cases are far more informative than an
        # isolated wording match. Keep line compatibility mandatory, then use
        # the whole-case score only as a tie-break/boost.
        ranked.append((line_score + 0.25 * case_scores.get(old.game, 0.0), old))
    return sorted(ranked, key=lambda pair: (pair[0], pair[1].game), reverse=True)[:limit]


def case_similarities(
    current: dict[int, invoice_lines.InvoiceLine],
    history: list[Comparable],
) -> dict[int, float]:
    """Similarity of the whole invoice, used to recognize repeated templates."""
    current_tokens = [tokens(line.description) for line in current.values()]
    by_game: dict[int, list[set[str]]] = {}
    for old in history:
        by_game.setdefault(old.game, []).append(tokens(old.description))
    out = {}
    for game, old_tokens in by_game.items():
        if not current_tokens or not old_tokens:
            continue
        best = []
        for left in current_tokens:
            scores = [len(left & right) / len(left | right) for right in old_tokens if left | right]
            best.append(max(scores, default=0.0))
        coverage = min(len(current_tokens), len(old_tokens)) / max(len(current_tokens), len(old_tokens))
        out[game] = (sum(best) / len(best)) * coverage
    return out


@lru_cache(maxsize=8)
def _history_before(game_id: int, cache_root: str, cases_root: str) -> tuple[Comparable, ...]:
    history: list[Comparable] = []
    cache = Path(cache_root)
    cases = Path(cases_root)
    for path in sorted(cache.glob("field_*.json")):
        old_game = int(path.stem.split("_")[1])
        if old_game >= game_id:
            continue
        case_dir = cases / f"case_{old_game:02d}"
        if not case_dir.exists():
            continue
        names, rows = field_analysis.load_field(old_game)
        facts = field_analysis.line_facts(old_game, names, rows)
        parsed = invoice_lines.parse(case_dir)
        for index, line in parsed.items():
            fact = facts.get(index)
            if fact is None or (fact.t_lo <= 0 and not fact.bounded):
                continue
            history.append(Comparable(
                game=old_game,
                index=index,
                description=line.description,
                quantity=line.quantity,
                unit=line.unit,
                category=categories.classify(line.description),
                threshold_low=fact.t_lo,
                threshold_high=fact.t_hi,
            ))
    return tuple(history)


def _threshold_text(item: Comparable) -> str:
    if math.isinf(item.threshold_high):
        return f"at least EUR {item.threshold_low:.2f}"
    return f"EUR {item.threshold_low:.2f} to {item.threshold_high:.2f}"


def historical_context(
    game_id: int,
    case_dir: Path,
    *,
    cache_root: Path | None = None,
    cases_root: Path | None = None,
) -> str:
    """Return a bounded prompt section of unit-aware, censored comparables."""
    cache_root = cache_root or field_analysis.CACHE
    cases_root = cases_root or Path(case_dir).parent
    current = invoice_lines.parse(case_dir)
    history = list(_history_before(game_id, str(cache_root), str(cases_root)))
    if not current or not history:
        return ""

    case_scores = case_similarities(current, history)
    strongest_case = max(case_scores.items(), key=lambda item: item[1], default=None)
    lines = [
        "HISTORICAL COMPLETED-ROUND COMPARABLES (censored public evidence):",
        "Use these as anchors only. Adapt for wording, scope, quantity and unit. "
        "A threshold bracket is not an invoice price and must never be copied blindly.",
    ]
    if strongest_case and strongest_case[1] >= 0.35:
        lines.append(
            f"Whole-invoice retrieval: completed game {strongest_case[0]} is a strong "
            f"case-template match (similarity={strongest_case[1]:.2f}); prefer compatible "
            "lines from that case over isolated generic wording matches."
        )
    used = 0
    for index, line in current.items():
        matches = rank_matches(line, history, case_scores=case_scores)
        if not matches:
            continue
        components = invoice_lines.decompose_scope(line.description)
        betterment = invoice_lines.has_betterment(line.description)
        lines.append(
            f"Current line {index}: {line.description} "
            f"[qty={line.quantity if line.quantity is not None else '?'} {line.unit or '?'}]"
        )
        if len(components) > 1:
            lines.append(
                "  Composite-scope parse (price once at line level): " + " | ".join(components)
            )
        if betterment:
            lines.append(
                "  Betterment detected: estimate only the ordinary like-for-like covered "
                f"baseline described as '{invoice_lines.ordinary_baseline_text(line.description)}'."
            )
        for score, old in matches:
            lines.append(
                f"- game {old.game} line {old.index}: {old.description} "
                f"[qty={old.quantity if old.quantity is not None else '?'} {old.unit or '?'}]; "
                f"public fair-threshold evidence {_threshold_text(old)}; similarity={score:.2f}"
            )
            used += 1
            if used >= MAX_TOTAL_MATCHES:
                break
        if used >= MAX_TOTAL_MATCHES:
            break
    if not used:
        return ""
    return "\n".join(lines)[:MAX_CONTEXT_CHARS]


def implied_threshold(current: invoice_lines.InvoiceLine, old: Comparable) -> float | None:
    """What one comparable implies the current line's threshold is.

    The public record gives an interval, so the midpoint is used when it is
    two-sided and the proven lower bound when it is open above. Quantity is only
    divided through for genuinely measured work: a "3 pcs" bundle is one scope,
    not three, so rescaling it by quantity would invent money.
    """
    centre = (
        old.threshold_low
        if math.isinf(old.threshold_high)
        else (old.threshold_low + old.threshold_high) / 2
    )
    if centre <= 0:
        return None
    measured = {"measured_area_length", "measured_time"}
    current_kind = categories.quantity_kind(current.unit)
    old_kind = categories.quantity_kind(old.unit)
    if (
        current_kind in measured
        and old_kind in measured
        and current.quantity
        and old.quantity
        and current.quantity > 0
        and old.quantity > 0
    ):
        return centre / old.quantity * current.quantity
    return centre


def implied_bracket(current: invoice_lines.InvoiceLine, old: Comparable) -> tuple[float, float]:
    """Scale one comparable's full censored bracket to the current quantity."""
    scale = 1.0
    measured = {"measured_area_length", "measured_time"}
    if (
        categories.quantity_kind(current.unit) in measured
        and categories.quantity_kind(old.unit) in measured
        and current.quantity
        and old.quantity
        and current.quantity > 0
        and old.quantity > 0
    ):
        scale = current.quantity / old.quantity
    high = old.threshold_high * scale if math.isfinite(old.threshold_high) else math.inf
    return old.threshold_low * scale, high


def _weighted_quantile(values: list[tuple[float, float]], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    target = min(max(q, 0.0), 1.0) * sum(weight for _, weight in ordered)
    running = 0.0
    for value, weight in ordered:
        running += weight
        if running >= target:
            return value
    return ordered[-1][0]


# The reviewer accepts only below a conservative lower-tail estimate. A proven
# lower bound is already one-sided conservative evidence; an additional 0.8
# haircut was tested and lost total, worst-round and game-37 score versus using
# that bound directly. Unmatched lines remain at zero.
FALLBACK_LIMIT_QUANTILE = 1.0 / 3.0
FALLBACK_LIMIT_SAFETY = 1.00


def decisions_from_history(
    game_id: int,
    case_dir: Path,
    *,
    floor: float = 0.0,
    cache_root: Path | None = None,
    cases_root: Path | None = None,
) -> dict[int, HistoricalDecision]:
    """Build independent issuer charges and reviewer limits from comparables.

    Charges use the weighted median of comparable threshold centres. Limits use
    the one-third quantile of *proven lower bounds*. This makes the
    fallback genuinely two-sided while refusing to accept anything on an
    unmatched or only zero-bounded line.
    """
    cache_root = cache_root or field_analysis.CACHE
    cases_root = cases_root or Path(case_dir).parent
    current = invoice_lines.parse(case_dir)
    if not current:
        return {}
    history = list(_history_before(game_id, str(cache_root), str(cases_root)))
    if not history:
        return {
            index: HistoricalDecision(floor, 0.0, 0.0, math.inf, 0, 0.0)
            for index in current
        }
    case_scores = case_similarities(current, history)
    out: dict[int, HistoricalDecision] = {}
    for index, line in current.items():
        matches = rank_matches(line, history, limit=5, case_scores=case_scores)
        centres: list[tuple[float, float]] = []
        lows: list[tuple[float, float]] = []
        highs: list[tuple[float, float]] = []
        for score, old in matches:
            value = implied_threshold(line, old)
            low, high = implied_bracket(line, old)
            weight = max(score, 1e-6)
            if value is not None and value > 0:
                centres.append((value, weight))
            if low > 0:
                lows.append((low, weight))
            if math.isfinite(high) and high > 0:
                highs.append((high, weight))
        if not centres:
            out[index] = HistoricalDecision(floor, 0.0, 0.0, math.inf, 0, 0.0)
            continue
        charge = max(floor, _weighted_quantile(centres, 0.50))
        lower = _weighted_quantile(lows, FALLBACK_LIMIT_QUANTILE) if lows else 0.0
        upper = _weighted_quantile(highs, 0.50) if highs else math.inf
        limit = FALLBACK_LIMIT_SAFETY * lower
        # The issuer and reviewer decisions remain independent, but a retrieved
        # limit should never exceed the upper evidence for the same line.
        if math.isfinite(upper):
            limit = min(limit, upper)
        out[index] = HistoricalDecision(
            charge=round(charge, 2),
            limit=round(max(0.0, limit), 2),
            threshold_low=round(lower, 2),
            threshold_high=round(upper, 2) if math.isfinite(upper) else math.inf,
            match_count=len(centres),
            strongest_similarity=max((score for score, _ in matches), default=0.0),
        )
    return out


def price_from_history(
    game_id: int,
    case_dir: Path,
    *,
    floor: float = 0.0,
    cache_root: Path | None = None,
    cases_root: Path | None = None,
) -> dict[int, float]:
    """Price every printed line from comparable settled lines, with no model call.

    This is the model-free fallback. It charges the similarity-weighted median of
    what the nearest completed lines imply, and leaves a line at ``floor`` when
    nothing matches confidently. Only the charge is produced; the caller keeps the
    acceptance limit at zero, so this can add income but never reviewer cost.
    """
    decisions = decisions_from_history(
        game_id,
        case_dir,
        floor=floor,
        cache_root=cache_root,
        cases_root=cases_root,
    )
    return {index: decision.charge for index, decision in decisions.items()}
