"""Our model's per-line estimates for every completed game.

Preference order matters for honest replay: the preliminary analysis is what was
actually submitted live, so it is used ahead of any later re-analysis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
CACHE = ROOT / "backtest_cache"


@dataclass(frozen=True)
class Estimate:
    index: int
    best: float
    conservative: float
    covered: bool

    @property
    def reference(self) -> float:
        return self.best


def _from_analysis(path: Path) -> dict[int, Estimate]:
    blob = json.loads(path.read_text())
    out = {}
    for line in blob["lines"]:
        covered = line["coverage"] != "excluded" and line["related"]
        # The live validator promotes a related exclusion carrying a positive
        # baseline to "uncertain"; older artifacts predate it, so recover the
        # same intent here rather than replaying a bug we have already fixed.
        if not covered and line["related"] and max(line["estimated_fair_gross"], line["conservative_fair_gross"]) > 0:
            covered = True
        out[line["index"]] = Estimate(
            index=line["index"],
            best=float(line["estimated_fair_gross"]),
            conservative=float(min(line["conservative_fair_gross"], line["estimated_fair_gross"])),
            covered=covered,
        )
    return out


def load(game_id: int) -> dict[int, Estimate]:
    for name in (f"game_{game_id:02d}_analysis_prelim.json", f"game_{game_id:02d}_analysis.json"):
        path = ARTIFACTS / name
        if path.exists():
            return _from_analysis(path)
    cached = CACHE / f"est_{game_id:02d}.json"
    if cached.exists():
        blob = json.loads(cached.read_text())
        return {
            int(k): Estimate(index=int(k), best=float(v), conservative=float(v), covered=v > 0)
            for k, v in blob.items()
        }
    return {}


def available() -> list[int]:
    games = set()
    for path in ARTIFACTS.glob("game_*_analysis*.json"):
        games.add(int(path.stem.split("_")[1]))
    for path in CACHE.glob("est_*.json"):
        games.add(int(path.stem.split("_")[1]))
    return sorted(games)
