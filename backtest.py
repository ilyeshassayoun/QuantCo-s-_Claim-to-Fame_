"""Sweep charge/limit fractions across several completed games.

Tuning on a single round overfits: the payoff falls off a cliff once the charge
crosses t, and the cliff sits at t/estimate, which moves from case to case. This
scores each candidate fraction pair on every game we have ground truth for.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from claim_runner import ARTIFACTS, analyze_case, extract_case, get_key
from simulate import US, fetch, payoff, reconstruct

CACHE = Path("backtest_cache")
CHARGE_GRID = (0.5, 0.7, 0.8, 0.9, 1.0, 1.1)
LIMIT_GRID = (0.4, 0.6, 0.8, 1.0, 1.2, 1.5)


def estimates(game_id: int) -> dict[int, float] | None:
    """Model estimates for a game, analysing the case once and caching it."""
    CACHE.mkdir(exist_ok=True)
    cached = CACHE / f"est_{game_id:02d}.json"
    if cached.exists():
        return {int(k): v for k, v in json.loads(cached.read_text()).items()}
    try:
        case_dir = extract_case(game_id, get_key(game_id))
        analysis = analyze_case(game_id, case_dir)
    except Exception as exc:
        print(f"  game {game_id}: analysis failed ({exc})")
        return None
    out = {
        line.index: (max(line.estimated_fair_gross, line.conservative_fair_gross)
                     if line.coverage != "excluded" and line.related else 0.0)
        for line in analysis.lines
    }
    cached.write_text(json.dumps({str(k): v for k, v in out.items()}))
    return out


def game_field(game_id: int):
    CACHE.mkdir(exist_ok=True)
    cached = CACHE / f"field_{game_id:02d}.json"
    if cached.exists():
        blob = json.loads(cached.read_text())
        return blob["names"], blob["rows"]
    names, rows = fetch(game_id)
    cached.write_text(json.dumps({"names": names, "rows": rows}))
    return names, rows


def main() -> None:
    games = [int(g) for g in sys.argv[1:]] or [1, 2, 3, 4, 5, 6, 7]
    totals: dict[tuple[float, float], float] = {(c, l): 0.0 for c in CHARGE_GRID for l in LIMIT_GRID}
    per_game: dict[int, dict[tuple[float, float], float]] = {}

    for game_id in games:
        est = estimates(game_id)
        if not est:
            continue
        names, rows = game_field(game_id)
        charge, limit, t_lo, t_hi = reconstruct(names, rows)
        indices = sorted({i for (_, i) in charge})
        if not indices:
            print(f"  game {game_id}: no transaction data")
            continue
        opponents = [n for n in names if n != US]
        thresholds = {i: (t_lo[i] if t_hi[i] == float("inf") else (t_lo[i] + t_hi[i]) / 2) for i in indices}
        scores = {}
        for cf in CHARGE_GRID:
            for lf in LIMIT_GRID:
                cand = {i: (cf * est.get(i, 0.0), lf * est.get(i, 0.0)) for i in indices}
                net = payoff(cand, charge, limit, thresholds, opponents)
                scores[(cf, lf)] = net
                totals[(cf, lf)] += net
        per_game[game_id] = scores
        best = max(scores.items(), key=lambda kv: kv[1])
        print(f"  game {game_id}: {len(indices)} lines, best {best[0]} -> {best[1]:+.0f}")

    # Raw total lets one high-magnitude round dominate, so rank on the share of
    # each game's own best that a pair captures - every game then counts equally.
    best_per_game = {g: max(s.values()) for g, s in per_game.items()}

    def share(cf: float, lf: float) -> float:
        vals = []
        for g, s in per_game.items():
            top = best_per_game[g]
            vals.append(s[(cf, lf)] / top if top > 0 else 0.0)
        return sum(vals) / len(vals) if vals else 0.0

    rows = []
    for (cf, lf), total in totals.items():
        scores = [s[(cf, lf)] for s in per_game.values()]
        rows.append((share(cf, lf), cf, lf, total, min(scores), sum(v < 0 for v in scores)))
    rows.sort(key=lambda r: r[3], reverse=True)
    print(f"\n{'chg':>6}{'lim':>6}{'%of best':>10}{'total':>12}{'worst':>10}{'neg games':>11}")
    for sh, cf, lf, total, worst, negatives in rows[:12]:
        print(f"{cf:>6.2f}{lf:>6.2f}{sh * 100:>9.0f}%{total:>12.0f}{worst:>10.0f}{negatives:>11d}")


if __name__ == "__main__":
    main()
