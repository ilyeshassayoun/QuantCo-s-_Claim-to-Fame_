"""A searchable memory of every invoice line we have already seen settled.

The estimator prompt had been growing a hand-written rate card ("special drying
boreholes EUR 85-100 each"). That does not scale, cannot be validated, and goes
stale silently. This replaces it with data: each completed line is stored with
its text, trade, unit, quantity basis and the *interval* the public record proves
its hidden threshold lies in, and a new line retrieves its nearest comparables.

Everything here is stdlib. Similarity is TF-IDF cosine over word tokens, which is
crude next to an embedding model but needs no network call inside the 60-second
submission window and no new dependency in the live path.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import categories as C
import counterfactual as cf
import field_analysis as fa
import invoice_lines as il

CASES = Path(__file__).resolve().parent / "cases"
INF = float("inf")

# Words that carry no discriminating signal between invoice lines.
STOP = {
    "and", "of", "the", "for", "to", "in", "on", "with", "a", "an", "per", "incl",
    "including", "from", "by", "at", "as", "or", "into", "plus", "each", "all",
}


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Zä-üÄ-Ü]+", (text or "").lower())
    return [w for w in words if w not in STOP and len(w) > 2]


@dataclass(frozen=True)
class IndexedLine:
    game: int
    index: int
    description: str
    category: str
    unit: str
    quantity: float
    quantity_basis: str
    estimate: float
    t_low: float          # proven: threshold >= t_low
    t_high: float         # proven: threshold <  t_high  (inf when unbounded)
    tokens: tuple[str, ...]

    @property
    def bounded(self) -> bool:
        return self.t_high < INF

    @property
    def rate_low(self) -> float:
        """Lower bound on the per-unit rate the threshold implies."""
        return self.t_low / self.quantity if self.quantity > 0 else self.t_low

    @property
    def rate_high(self) -> float:
        return self.t_high / self.quantity if self.quantity > 0 else self.t_high


@dataclass
class Retrieval:
    """What the memory can say about a line we have not priced yet."""

    neighbours: list[tuple[float, IndexedLine]]
    similarity: float           # best match, 0..1
    sample_size: int

    def rate_quantiles(self, probs=(0.1, 0.5, 0.9)) -> list[float] | None:
        """Similarity-weighted quantiles of the neighbours' implied unit rate.

        Each neighbour contributes an interval, so the midpoint is used where the
        interval is two-sided and the proven lower bound where it is not. The
        censored model in ``threshold_model`` handles the intervals properly; this
        is the cheap summary used for prompting and for the offline fallback.
        """
        points = []
        for weight, line in self.neighbours:
            if line.bounded:
                value = (line.rate_low + line.rate_high) / 2
            elif line.t_low > 0:
                value = line.rate_low
            else:
                continue
            points.append((value, weight))
        if not points:
            return None
        points.sort()
        total = sum(w for _, w in points)
        out, seen, k = [], 0.0, 0
        for p in probs:
            target = p * total
            while k < len(points) - 1 and seen + points[k][1] < target:
                seen += points[k][1]
                k += 1
            out.append(points[k][0])
        return out


def build(games: list[int] | None = None, estimates_for=None) -> list[IndexedLine]:
    """Index the completed games. Pass an explicit list to avoid leakage."""
    import estimates as est_module

    estimates_for = estimates_for or est_module.load
    out: list[IndexedLine] = []
    for game in games if games is not None else fa.available_games():
        case = CASES / f"case_{game:02d}"
        parsed = il.parse(case) if case.exists() else {}
        try:
            names, rows = fa.load_field(game)
        except FileNotFoundError:
            continue
        facts = fa.line_facts(game, names, rows)
        ests = estimates_for(game)
        for index, f in facts.items():
            line = parsed.get(index)
            description = line.description if line else ""
            unit = line.unit if line else ""
            quantity = (line.quantity if line and line.quantity else 1.0) or 1.0
            basis = C.quantity_kind(unit)
            # Only genuinely measured work divides through by its quantity; a
            # "3 pcs" bundle is one scope, not three.
            if basis not in {"measured_area_length", "measured_time"}:
                quantity = 1.0
            e = ests.get(index)
            out.append(IndexedLine(
                game=game,
                index=index,
                description=description,
                category=C.classify(description),
                unit=unit,
                quantity=quantity,
                quantity_basis=basis,
                estimate=(e.reference if e else 0.0),
                t_low=f.t_lo,
                t_high=f.t_hi,
                tokens=tuple(tokens(description)),
            ))
    return out


class Index:
    """TF-IDF cosine retrieval with a hard unit-compatibility filter."""

    def __init__(self, lines: list[IndexedLine]):
        self.lines = lines
        self.df: Counter = Counter()
        for line in lines:
            self.df.update(set(line.tokens))
        self.n = max(len(lines), 1)
        self._vectors = [self._vector(line.tokens) for line in lines]

    def _vector(self, toks) -> dict[str, float]:
        if not toks:
            return {}
        counts = Counter(toks)
        vector = {
            term: (1 + math.log(count)) * math.log((1 + self.n) / (1 + self.df.get(term, 0)))
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {term: v / norm for term, v in vector.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(term, 0.0) for term, v in a.items())

    def query(
        self,
        description: str,
        *,
        unit: str = "",
        category: str | None = None,
        limit: int = 12,
        min_similarity: float = 0.05,
    ) -> Retrieval:
        basis = C.quantity_kind(unit)
        category = category or C.classify(description)
        probe = self._vector(tokens(description))
        scored: list[tuple[float, IndexedLine]] = []
        for vector, line in zip(self._vectors, self.lines):
            similarity = self._cosine(probe, vector)
            # A rate per m2 tells us nothing about a flat-rate bundle, so an
            # incompatible quantity basis is excluded rather than down-weighted.
            if basis != line.quantity_basis and "unknown" not in (basis, line.quantity_basis):
                similarity *= 0.25
            if line.category == category:
                similarity += 0.10
            if similarity >= min_similarity:
                scored.append((similarity, line))
        scored.sort(key=lambda pair: -pair[0])
        top = scored[:limit]
        return Retrieval(
            neighbours=top,
            similarity=(top[0][0] if top else 0.0),
            sample_size=len(top),
        )


def evidence_block(retrieval: Retrieval, quantity: float = 1.0) -> str:
    """Comparable-line evidence, formatted for the estimator prompt."""
    if not retrieval.neighbours:
        return ""
    quantiles = retrieval.rate_quantiles()
    lines = []
    for weight, line in retrieval.neighbours[:6]:
        high = "open" if not line.bounded else f"{line.t_high:.0f}"
        lines.append(
            f"  - {line.description[:60]!r} (game {line.game}, {line.quantity:g} {line.unit or 'unit'}): "
            f"settled threshold between {line.t_low:.0f} and {high}; we estimated {line.estimate:.0f}"
        )
    header = (
        f"COMPARABLE SETTLED LINES ({retrieval.sample_size} matches, "
        f"best similarity {retrieval.similarity:.2f}):"
    )
    footer = ""
    if quantiles:
        low, mid, high = quantiles
        unit_note = " per unit" if quantity != 1 else ""
        footer = (
            f"\n  Implied gross rate{unit_note} across those matches: "
            f"10th {low:.0f}, median {mid:.0f}, 90th {high:.0f}."
        )
    return header + "\n" + "\n".join(lines) + footer
