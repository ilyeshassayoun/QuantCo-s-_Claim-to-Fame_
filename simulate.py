"""Replay a completed game to score candidate (charge, limit) strategies.

Reconstructs each opponent's charge and acceptance limit from public transaction
records, brackets the hidden threshold from rejection payouts, then recomputes
the payoff table from GAME_DESCRIPTION for any strategy we might have submitted.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from claim_runner import ARTIFACTS, BASE_URL, api_session

LEADERBOARD = f"{BASE_URL}/leaderboard/api"
US = "harissa eagles"


def fetch(game_id: int):
    with api_session() as session:
        names = [i["team_name"] for i in session.get(f"{LEADERBOARD}/matrix", timeout=20).json()["items"]]
        rows = []
        for team in names:
            params = {"team": team, "game_id": game_id, "page_size": 1000}
            rows.extend(session.get(f"{LEADERBOARD}/transactions", params=params, timeout=30).json()["items"])
    unique = {(r["issuer"], r["reviewer"], r["line_item_index"]): r for r in rows}
    return names, list(unique.values())


def reconstruct(names, rows):
    """Recover per-team charges, limit brackets, and threshold brackets."""
    charge: dict[tuple[str, int], float] = {}
    accepted_at: dict[tuple[str, int], float] = defaultdict(float)
    rejected_at: dict[tuple[str, int], float] = defaultdict(lambda: float("inf"))
    t_lo: dict[int, float] = defaultdict(float)
    t_hi: dict[int, float] = defaultdict(lambda: float("inf"))

    for r in rows:
        idx, a = r["line_item_index"], r["amount"]
        if a > 0:
            charge[(r["issuer"], idx)] = max(charge.get((r["issuer"], idx), 0.0), a)
        if not r["accepted"] and a > 0:
            t_lo[idx] = max(t_lo[idx], a)  # paid despite rejection => a <= t

    for r in rows:
        idx = r["line_item_index"]
        a = charge.get((r["issuer"], idx), 0.0)
        if a <= 0:
            continue
        key = (r["reviewer"], idx)
        if r["accepted"]:
            accepted_at[key] = max(accepted_at[key], a)
        else:
            rejected_at[key] = min(rejected_at[key], a)
            if r["amount"] == 0:
                t_hi[idx] = min(t_hi[idx], a)  # rightful rejection => a > t

    limit: dict[tuple[str, int], float] = {}
    for team in names:
        for idx in {i for (_, i) in charge}:
            lo, hi = accepted_at[(team, idx)], rejected_at[(team, idx)]
            limit[(team, idx)] = lo if hi == float("inf") else (lo + hi) / 2 if hi > lo else lo
    return charge, limit, t_lo, t_hi


def payoff(lines, charge, limit, thresholds, opponents):
    """Net for us across every matchup, per the official payoff table.

    An accepted charge is paid in full even when it exceeds the hidden fair-value
    threshold.  Earlier versions incorrectly capped accepted fraud at ``4 * t``;
    that understates the issuer upside and fails to reproduce official scores
    (most visibly game 22).
    """
    gets = pays = 0.0
    for idx, (a, b) in lines.items():
        t = thresholds[idx]
        for opp in opponents:
            # us as handyman
            if a > 0:
                if a <= t:
                    gets += a
                elif a <= limit.get((opp, idx), 0.0):
                    gets += a
            # us as insurance
            aj = charge.get((opp, idx), 0.0)
            if aj > 0:
                if aj <= t:
                    pays += aj if aj <= b else 1.5 * aj
                elif aj <= b:
                    pays += aj
    return gets - pays


def payoff_by_line(lines, charge, limit, thresholds, opponents):
    """Return the independently additive payoff contribution of every line."""
    return {
        idx: payoff({idx: pair}, charge, limit, thresholds, opponents)
        for idx, pair in lines.items()
    }


def main() -> None:
    game_id = int(sys.argv[1])
    names, rows = fetch(game_id)
    charge, limit, t_lo, t_hi = reconstruct(names, rows)
    indices = sorted({i for (_, i) in charge})
    opponents = [n for n in names if n != US]

    thresholds = {}
    for i in indices:
        lo, hi = t_lo[i], t_hi[i]
        thresholds[i] = lo if hi == float("inf") else (lo + hi) / 2
    print(f"Game {game_id}: thresholds (bracket midpoints)")
    for i in indices:
        hi = "inf" if t_hi[i] == float("inf") else f"{t_hi[i]:.0f}"
        print(f"  line {i}: t ~ {thresholds[i]:>9.2f}   bracket ({t_lo[i]:.0f}, {hi})")

    actual = {i: (charge.get((US, i), 0.0), limit.get((US, i), 0.0)) for i in indices}
    components = payoff_by_line(actual, charge, limit, thresholds, opponents)
    print(f"\nOur reconstructed submission scores {sum(components.values()):+.2f}")
    print(f"{'line':>6}{'charge':>12}{'limit':>12}{'net':>14}")
    for idx in indices:
        own_charge, own_limit = actual[idx]
        print(f"{idx:>6}{own_charge:>12.2f}{own_limit:>12.2f}{components[idx]:>+14.2f}")
    print()

    analysis_paths = [
        ARTIFACTS / f"game_{game_id:02d}_analysis.json",
        ARTIFACTS / f"game_{game_id:02d}_analysis_prelim.json",
    ]
    analysis_path = next((path for path in analysis_paths if path.exists()), None)
    if analysis_path is None:
        raise FileNotFoundError(f"No saved analysis found for game {game_id}")
    analysis = json.loads(analysis_path.read_text())
    est = {l["index"]: max(l["estimated_fair_gross"], l["conservative_fair_gross"]) for l in analysis["lines"]}
    covered = {l["index"]: l["coverage"] != "excluded" and l["related"] for l in analysis["lines"]}

    print(f"{'charge x':>9}{'limit x':>9}{'net':>13}")
    best = None
    for cf in (0.5, 0.7, 0.85, 1.0, 1.2, 1.5):
        for lf in (0.7, 1.0, 1.3, 1.6, 2.0):
            cand = {i: ((cf * est[i], lf * est[i]) if covered.get(i) else (0.0, 0.0)) for i in indices}
            net = payoff(cand, charge, limit, thresholds, opponents)
            best = max(best or (net, cf, lf), (net, cf, lf))
            print(f"{cf:>9.2f}{lf:>9.2f}{net:>13.2f}")
    print(f"\nbest: charge {best[1]}x est, limit {best[2]}x est -> {best[0]:+.2f}")

    perfect = {i: ((thresholds[i], thresholds[i]) if thresholds[i] > 0 else (0.0, 0.0)) for i in indices}
    print(f"perfect knowledge (a = b = t) -> {payoff(perfect, charge, limit, thresholds, opponents):+.2f}")


if __name__ == "__main__":
    main()
