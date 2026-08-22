"""Empirical distribution of t / estimate, and the fractions it implies."""
import json, statistics as st
from pathlib import Path
from simulate import reconstruct

CACHE = Path("backtest_cache")
pairs = []  # (estimate, t, game, line)
for f in sorted(CACHE.glob("field_*.json")):
    g = int(f.stem.split("_")[1])
    est_f = CACHE / f"est_{g:02d}.json"
    if not est_f.exists():
        continue
    est = {int(k): v for k, v in json.loads(est_f.read_text()).items()}
    blob = json.loads(f.read_text())
    charge, limit, t_lo, t_hi = reconstruct(blob["names"], blob["rows"])
    for i in sorted({idx for (_, idx) in charge}):
        e = est.get(i, 0.0)
        if e <= 0:
            continue  # model called it excluded; no ratio to measure
        lo, hi = t_lo[i], t_hi[i]
        if hi == float("inf"):
            continue  # unbounded above; ratio would be a lower bound only
        pairs.append((e, (lo + hi) / 2, g, i))

ratios = sorted(t / e for e, t, _, _ in pairs)
n = len(ratios)
print(f"{n} lines with a bounded threshold and a positive estimate\n")
def q(p): return ratios[min(n - 1, int(p * n))]
for p in (0.1, 0.25, 0.5, 0.75, 0.9):
    print(f"  {int(p*100):>2}th percentile of t/est: {q(p):.2f}")
print(f"  mean {st.mean(ratios):.2f}   median {st.median(ratios):.2f}")

# Charge c*est earns from everyone when c <= t/est. Ignoring fraud-zone income
# (a conservative floor), expected take is proportional to c * P(ratio >= c).
print("\n  charge  P(<=t)   expected take (relative)")
best = None
for c in [round(0.1 * k, 2) for k in range(2, 16)]:
    p_fair = sum(r >= c for r in ratios) / n
    take = c * p_fair
    best = max(best or (take, c, p_fair), (take, c, p_fair))
    print(f"  {c:>6.2f}  {p_fair:>6.2f}   {take:>6.3f}")
print(f"\n  best charge fraction: {best[1]:.2f}  (covers t in {best[2]*100:.0f}% of lines)")
print(f"  limit should approximate t: median ratio {st.median(ratios):.2f}")

big = [(t / e) for e, t, _, _ in pairs if e >= 500]
small = [(t / e) for e, t, _, _ in pairs if e < 500]
if big and small:
    print(f"\n  est >= 500 (n={len(big):>2}): median t/est {st.median(big):.2f}")
    print(f"  est <  500 (n={len(small):>2}): median t/est {st.median(small):.2f}")
