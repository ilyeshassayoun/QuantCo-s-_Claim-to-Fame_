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
) -> list[tuple[float, Comparable]]:
    ranked = [(similarity(current, old), old) for old in history]
    ranked = [pair for pair in ranked if pair[0] >= MIN_SIMILARITY]
    return sorted(ranked, key=lambda pair: (pair[0], pair[1].game), reverse=True)[:limit]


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

    lines = [
        "HISTORICAL COMPLETED-ROUND COMPARABLES (censored public evidence):",
        "Use these as anchors only. Adapt for wording, scope, quantity and unit. "
        "A threshold bracket is not an invoice price and must never be copied blindly.",
    ]
    used = 0
    for index, line in current.items():
        matches = rank_matches(line, history)
        if not matches:
            continue
        lines.append(
            f"Current line {index}: {line.description} "
            f"[qty={line.quantity if line.quantity is not None else '?'} {line.unit or '?'}]"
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
