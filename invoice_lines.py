"""Parse the POS / description / quantity / unit table out of a case's invoices.

``invoice_indices`` in the runner only recovers the printed numbers.  Analysis
also needs what each line actually says, so this reads the same table by column
position and keeps the text with it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

POS_X = (40, 70)
TABLE_Y = (240, 780)


@dataclass
class InvoiceLine:
    index: int
    description: str
    quantity: float | None
    unit: str


BETTERMENT_RE = re.compile(
    r"\b(?:premium|designer|upgrade(?:d)?|larger|newer|higher[- ]output|luxury|"
    r"decorative|chosen for appearance|superior)\b",
    re.IGNORECASE,
)


def has_betterment(description: str) -> bool:
    """Whether a line explicitly contains an upgrade over like-for-like repair."""
    return bool(BETTERMENT_RE.search(description or ""))


def ordinary_baseline_text(description: str) -> str:
    """Remove upgrade adjectives while retaining the damaged item's base scope.

    This is deliberately lexical rather than monetary: it helps retrieval find
    ordinary replacements, but never invents a discount or a covered amount.
    """
    text = BETTERMENT_RE.sub("ordinary", description or "")
    return re.sub(r"\s+", " ", text).strip(" ,;-/")


def decompose_scope(description: str) -> list[str]:
    """Split a composite invoice description into auditable service components.

    Invoice prose commonly bundles diagnosis, access, repair and reinstatement
    into one flat-rate line. The pieces are exposed to retrieval and the model,
    but pricing still happens once at line level, which prevents double billing.
    """
    text = re.sub(r"\s+", " ", description or "").strip()
    if not text:
        return []
    pieces = re.split(
        r"\s*(?:;|\+|\band\b|\bincluding\b|\bincl\.?\b|\bplus\b)\s*",
        text,
        flags=re.IGNORECASE,
    )
    cleaned: list[str] = []
    for piece in pieces:
        piece = piece.strip(" ,;-/")
        if len(re.findall(r"[A-Za-z0-9]+", piece)) < 2:
            continue
        if piece.lower() not in {item.lower() for item in cleaned}:
            cleaned.append(piece)
    return cleaned if len(cleaned) > 1 else [text]


def parse(case_dir: Path) -> dict[int, InvoiceLine]:
    out: dict[int, InvoiceLine] = {}
    for pdf in sorted(Path(case_dir).rglob("*.pdf")):
        with pymupdf.open(pdf) as document:
            for page in document:
                rows: dict[float, list] = {}
                for x0, y0, x1, _y1, word, *_ in page.get_text("words"):
                    if not (TABLE_Y[0] <= y0 <= TABLE_Y[1]):
                        continue
                    key = round(y0 / 4)
                    rows.setdefault(key, []).append((x0, word))
                ordered = [sorted(v) for _, v in sorted(rows.items())]
                current: InvoiceLine | None = None
                for row in ordered:
                    first_x, first_word = row[0]
                    starts_line = POS_X[0] <= first_x <= POS_X[1] and re.fullmatch(r"\d{1,3}", first_word)
                    text_words = [w for x, w in row if x > POS_X[1]]
                    if starts_line:
                        # Trailing numeric/unit columns sit to the right of the text.
                        qty, unit, desc = _split_tail(text_words)
                        current = InvoiceLine(int(first_word), desc, qty, unit)
                        out.setdefault(current.index, current)
                    elif current is not None and text_words:
                        qty, unit, extra = _split_tail(text_words)
                        current.description = (current.description + " " + extra).strip()
                        if current.quantity is None and qty is not None:
                            current.quantity, current.unit = qty, unit
    return out


def _split_tail(words: list[str]) -> tuple[float | None, str, str]:
    """Separate a trailing "<amount> <unit>" from the description words."""
    qty: float | None = None
    unit = ""
    tail = list(words)
    while tail and not re.fullmatch(r"-?\d+(?:[.,]\d+)?", tail[-1]):
        unit = (tail.pop() + " " + unit).strip()
        if len(unit.split()) > 2:
            return None, "", " ".join(words)
    if tail and re.fullmatch(r"-?\d+(?:[.,]\d+)?", tail[-1]):
        qty = float(tail.pop().replace(",", "."))
    else:
        return None, "", " ".join(words)
    return qty, unit, " ".join(tail)
