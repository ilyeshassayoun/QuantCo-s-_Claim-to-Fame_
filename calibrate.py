"""Bracket each line item's hidden threshold t from public leaderboard transactions.

A rejected transaction still pays the issuer when a <= t, so a rejection that paid
is a lower bound on t and a rejection that paid nothing is an upper bound.
"""

from __future__ import annotations

import sys
from collections import defaultdict

from claim_runner import BASE_URL, api_session

LEADERBOARD = f"{BASE_URL}/leaderboard/api"


def teams(session) -> list[str]:
    matrix = session.get(f"{LEADERBOARD}/matrix", timeout=15).json()
    return [item["team_name"] for item in matrix["items"]]


def brackets(game_id: int) -> dict[int, tuple[float, float, dict[str, float]]]:
    lower: dict[int, float] = defaultdict(float)
    upper: dict[int, float] = defaultdict(lambda: float("inf"))
    charges: dict[int, dict[str, float]] = defaultdict(dict)
    with api_session() as session:
        for team in teams(session):
            params = {"team": team, "game_id": game_id, "page_size": 1000}
            rows = session.get(f"{LEADERBOARD}/transactions", params=params, timeout=20).json()["items"]
            for row in rows:
                if row["issuer"] != team or row["accepted"]:
                    continue
                index, amount = row["line_item_index"], row["amount"]
                if amount > 0:
                    charges[index][team] = amount
                    lower[index] = max(lower[index], amount)
    return {i: (lower[i], upper[i], charges[i]) for i in sorted(set(lower) | set(upper))}


def main() -> None:
    game_id = int(sys.argv[1])
    with api_session() as session:
        names = teams(session)
        rejected_zero: dict[int, dict[str, float]] = defaultdict(dict)
        paid: dict[int, dict[str, float]] = defaultdict(dict)
        issued: dict[int, dict[str, float]] = defaultdict(dict)
        for team in names:
            params = {"team": team, "game_id": game_id, "page_size": 1000}
            rows = session.get(f"{LEADERBOARD}/transactions", params=params, timeout=20).json()["items"]
            for row in rows:
                if row["issuer"] != team:
                    continue
                index = row["line_item_index"]
                issued[index][team] = max(issued[index].get(team, 0.0), row["amount"])
                if not row["accepted"]:
                    (paid if row["amount"] > 0 else rejected_zero)[index][team] = row["amount"]

    print(f"Game {game_id} — threshold brackets from rejection payouts\n")
    for index in sorted(issued):
        lo = max(paid[index].values(), default=0.0)
        # A team rejected with no payout charged above t, but we only know its
        # charge from a matchup where someone accepted it.
        above = {t: issued[index][t] for t in rejected_zero[index] if issued[index].get(t, 0) > 0}
        hi = min(above.values(), default=float("inf"))
        band = f"{lo:>9.2f} < t" + (f" < {hi:<9.2f}" if hi < float("inf") else "  (no upper bound)")
        print(f"  line {index}: {band}")
        if lo and hi < float("inf") and lo >= hi:
            print("      inconsistent bracket — charges were capped or tied")
    print("\nPer-line charges by team (max observed):")
    for index in sorted(issued):
        ranked = sorted(issued[index].items(), key=lambda kv: -kv[1])
        print(f"  line {index}: " + ", ".join(f"{t}={v:.0f}" for t, v in ranked[:8]))


if __name__ == "__main__":
    main()
