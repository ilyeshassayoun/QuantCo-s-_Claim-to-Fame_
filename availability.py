"""Submission availability and latency, read from the immutable payload records.

Reliability is a scoring property, not an operational footnote: a round with no
submission forfeits about 28,100 points of issuer income. Every stage that ever
reached the API left a `game_XX_submitted_STAGE.json` behind, so this measures
what actually happened rather than what the log says was attempted.
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = ("insurance", "retrieval", "prelim", "coverage_review", "refined")
STRENGTH = {"insurance": 1, "retrieval": 2, "prelim": 3, "coverage_review": 4, "refined": 4}


def records(directory: Path | None = None) -> dict[int, dict[str, dict]]:
    directory = directory or (ROOT / "artifacts")
    out: dict[int, dict[str, dict]] = {}
    for path in sorted(directory.glob("game_*_submitted_*.json")):
        parts = path.stem.split("_")
        game = int(parts[1])
        stage = "_".join(parts[3:])
        try:
            out.setdefault(game, {})[stage] = json.loads(path.read_text())
        except Exception:
            continue
    return out


def percentiles(values: list[float], probs=(0.5, 0.9, 1.0)) -> list[float]:
    if not values:
        return [0.0 for _ in probs]
    ordered = sorted(values)
    return [ordered[min(len(ordered) - 1, int(p * len(ordered)))] for p in probs]


def report(directory: Path | None = None, first_game: int | None = None) -> str:
    data = records(directory)
    if first_game is not None:
        data = {g: v for g, v in data.items() if g >= first_game}
    if not data:
        return "no submission records found"
    games = sorted(data)
    strongest = {g: max(v, key=lambda s: STRENGTH.get(s, 0)) for g, v in data.items()}
    complete = [g for g in games if STRENGTH.get(strongest[g], 0) >= STRENGTH["prelim"]]
    # A round with no record at all is the failure that matters most, and it is
    # invisible if only the records present are counted.
    expected = list(range(games[0], games[-1] + 1))
    missing = [g for g in expected if g not in data]
    lines = [
        f"submission records for games {games[0]}-{games[-1]} ({len(expected)} scheduled)",
        f"  rounds with any submission      {len(games)}/{len(expected)} "
        f"({len(games) / len(expected) * 100:.0f}%)",
        f"  rounds reaching a model payload {len(complete)}/{len(expected)} "
        f"({len(complete) / len(expected) * 100:.0f}%)",
    ]
    if missing:
        lines.append(f"  ROUNDS WITH NO SUBMISSION AT ALL: {missing}")
    for stage in STAGES:
        elapsed = [v[stage]["elapsed_seconds"] for v in data.values() if stage in v]
        if not elapsed:
            continue
        p50, p90, worst = percentiles(elapsed)
        lines.append(
            f"  {stage:<16} n={len(elapsed):<3} median {p50:>5.1f}s  p90 {p90:>5.1f}s  worst {worst:>5.1f}s"
        )
    late = [g for g, v in data.items()
            if any(record["elapsed_seconds"] > 55 for record in v.values())]
    if late:
        lines.append(f"  rounds with a stage past 55s: {late}")
    revisions = {v[stage].get("revision") for v in data.values() for stage in v}
    known = sorted(r for r in revisions if r)
    if known:
        lines.append(f"  code revisions observed: {', '.join(known)}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
