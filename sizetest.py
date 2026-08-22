"""Compare a flat fraction pair against size-dependent ones on every scored game."""
import json
from pathlib import Path
from simulate import US, payoff, reconstruct

CACHE = Path("backtest_cache")
BIG = 500.0

def load(g):
    f, e = CACHE / f"field_{g:02d}.json", CACHE / f"est_{g:02d}.json"
    if not (f.exists() and e.exists()):
        return None
    est = {int(k): v for k, v in json.loads(e.read_text()).items()}
    blob = json.loads(f.read_text())
    charge, limit, t_lo, t_hi = reconstruct(blob["names"], blob["rows"])
    idx = sorted({i for (_, i) in charge})
    if not idx:
        return None
    th = {i: (t_lo[i] if t_hi[i] == float("inf") else (t_lo[i] + t_hi[i]) / 2) for i in idx}
    opp = [n for n in blob["names"] if n != US]
    return est, charge, limit, th, opp, idx

GAMES = [g for g in range(1, 13)]
def score(name, cf_small, lf_small, cf_big, lf_big):
    total, worst, neg = 0.0, None, 0
    for g in GAMES:
        d = load(g)
        if not d:
            continue
        est, charge, limit, th, opp, idx = d
        cand = {}
        for i in idx:
            e = est.get(i, 0.0)
            cf, lf = (cf_big, lf_big) if e >= BIG else (cf_small, lf_small)
            cand[i] = (cf * e, lf * e)
        net = payoff(cand, charge, limit, th, opp)
        total += net
        worst = net if worst is None else min(worst, net)
        neg += net < 0
    print(f"  {name:<34} total={total:>9.0f}  worst={worst:>9.0f}  neg={neg}")
    return total

print("Flat versus size-dependent (big = estimate >= 500):")
score("flat 0.80/0.80 (live now)", 0.80, 0.80, 0.80, 0.80)
score("flat 0.90/1.00 (best flat total)", 0.90, 1.00, 0.90, 1.00)
score("size: small .80/.80  big .50/.44", 0.80, 0.80, 0.50, 0.44)
score("size: small .80/.72  big .50/.44", 0.80, 0.72, 0.50, 0.44)
score("size: small .90/1.0  big .50/.50", 0.90, 1.00, 0.50, 0.50)
score("size: small .80/.80  big .60/.60", 0.80, 0.80, 0.60, 0.60)
score("size: small .90/1.0  big .60/.60", 0.90, 1.00, 0.60, 0.60)
