"""Recompute a/b from a saved analysis using the payoff-optimal rule, then submit.

Charging a <= t pays out against every opponent regardless of their limit, so the
charge sits below the best estimate rather than below the conservative one.
Wrongful acceptance costs the full amount while wrongful rejection costs only the
0.5a lawyer penalty, so the acceptance limit sits at/below the best estimate too.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from claim_runner import ARTIFACTS, CaseAnalysis, api_session, checked, BASE_URL

CHARGE_FRACTION = 0.78
LIMIT_FRACTION = 0.95


def rebuild(analysis: CaseAnalysis) -> list[dict]:
    payload = []
    for line in sorted(analysis.lines, key=lambda item: item.index):
        if line.coverage == "excluded" or not line.related:
            charge = limit = 0.0
        else:
            best = max(line.estimated_fair_gross, line.conservative_fair_gross)
            charge = round(CHARGE_FRACTION * best, 2)
            limit = round(LIMIT_FRACTION * best, 2)
        payload.append({"index": line.index, "charge_price": charge, "acceptance_limit": limit})
    return payload


def main() -> None:
    game_id = int(sys.argv[1])
    do_submit = "--submit" in sys.argv
    path = ARTIFACTS / f"game_{game_id:02d}_analysis.json"
    analysis = CaseAnalysis.model_validate_json(Path(path).read_text(encoding="utf-8"))
    payload = rebuild(analysis)
    print(json.dumps(payload, indent=2))
    if do_submit:
        with api_session() as session:
            result = checked(
                session.put(f"{BASE_URL}/api/games/{game_id}/submissions", json=payload, timeout=8),
                "submit",
            )
        print(f"SUBMITTED {len(result)} lines for game {game_id}")


if __name__ == "__main__":
    main()
