"""A posterior for the hidden threshold, fitted from interval-censored evidence.

The public record almost never reveals a threshold. It proves an interval: a
rejected charge that was still paid puts a floor under it, a rejected charge that
paid nothing puts a ceiling over it, and most lines get only one of the two.
Regressing on bracket midpoints throws away the one-sided lines entirely and
pretends the two-sided ones are exact, which makes every strategy look more
certain than it is.

So the likelihood here is the censored one:

    P(L < T <= U | features) = Phi((log U - mu)/sigma) - Phi((log L - mu)/sigma)

with the terms collapsing correctly when L is 0 or U is unbounded. That uses
every line, including the ones with an open bracket.

    mu_i = a0 + a1 * log(estimate_i) + category offset (partially pooled)

Category offsets shrink towards zero by n/(n + PRIOR_WEIGHT), so a category with
three observations barely moves and one with forty moves most of the way. Fitting
is Nelder-Mead over three parameters; no third-party dependency reaches the live
submission path.
"""

from __future__ import annotations

import math
import statistics as st
from dataclasses import dataclass, field

INF = float("inf")
PRIOR_WEIGHT = 15.0
MIN_SIGMA = 0.25
MAX_SIGMA = 3.0


def _phi(z: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@dataclass(frozen=True)
class Observation:
    game: int
    index: int
    category: str
    estimate: float
    t_low: float
    t_high: float


@dataclass
class ThresholdModel:
    a0: float
    a1: float
    sigma: float
    offsets: dict[str, float] = field(default_factory=dict)
    n: int = 0

    def mu(self, estimate: float, category: str) -> float:
        base = math.log(max(estimate, 1e-6))
        return self.a0 + self.a1 * base + self.offsets.get(category, 0.0)

    def quantile(self, estimate: float, category: str, p: float) -> float:
        """The p-quantile of the threshold posterior for one line."""
        if estimate <= 0:
            return 0.0
        return math.exp(self.mu(estimate, category) + self.sigma * _probit(p))

    def p_at_least(self, estimate: float, category: str, x: float) -> float:
        """P(threshold >= x) -- the probability that charging x is fair."""
        if x <= 0:
            return 1.0
        if estimate <= 0:
            return 0.0
        z = (math.log(x) - self.mu(estimate, category)) / self.sigma
        return 1.0 - _phi(z)

    def samples(self, estimate: float, category: str, count: int = 41) -> list[float]:
        """Equally spaced posterior quantiles, usable as importance samples."""
        if estimate <= 0:
            return [0.0] * count
        return [self.quantile(estimate, category, (k + 0.5) / count) for k in range(count)]


def _probit(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation)."""
    p = min(max(p, 1e-9), 1 - 1e-9)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def _interval_loglik(obs: Observation, a0: float, a1: float, sigma: float,
                     offset: float = 0.0) -> float:
    """log P(L < T <= U) for one censored observation."""
    if obs.estimate <= 0:
        return 0.0
    mu = a0 + a1 * math.log(max(obs.estimate, 1e-6)) + offset
    lower = 0.0 if obs.t_low <= 0 else _phi((math.log(obs.t_low) - mu) / sigma)
    upper = 1.0 if obs.t_high == INF else _phi((math.log(obs.t_high) - mu) / sigma)
    return math.log(max(upper - lower, 1e-12))


def _nelder_mead(objective, start: list[float], step: float = 0.4,
                 iterations: int = 400) -> list[float]:
    """Minimise a small smooth objective without pulling in scipy."""
    n = len(start)
    simplex = [list(start)]
    for i in range(n):
        point = list(start)
        point[i] += step
        simplex.append(point)
    values = [objective(p) for p in simplex]
    for _ in range(iterations):
        order = sorted(range(n + 1), key=lambda i: values[i])
        simplex = [simplex[i] for i in order]
        values = [values[i] for i in order]
        if abs(values[-1] - values[0]) < 1e-9:
            break
        centroid = [sum(p[i] for p in simplex[:-1]) / n for i in range(n)]
        worst = simplex[-1]
        reflected = [centroid[i] + (centroid[i] - worst[i]) for i in range(n)]
        f_ref = objective(reflected)
        if f_ref < values[0]:
            expanded = [centroid[i] + 2 * (centroid[i] - worst[i]) for i in range(n)]
            f_exp = objective(expanded)
            simplex[-1], values[-1] = (expanded, f_exp) if f_exp < f_ref else (reflected, f_ref)
        elif f_ref < values[-2]:
            simplex[-1], values[-1] = reflected, f_ref
        else:
            contracted = [centroid[i] + 0.5 * (worst[i] - centroid[i]) for i in range(n)]
            f_con = objective(contracted)
            if f_con < values[-1]:
                simplex[-1], values[-1] = contracted, f_con
            else:
                for i in range(1, n + 1):
                    simplex[i] = [(simplex[i][j] + simplex[0][j]) / 2 for j in range(n)]
                    values[i] = objective(simplex[i])
    best = min(range(n + 1), key=lambda i: values[i])
    return simplex[best]


def fit(observations: list[Observation], prior_weight: float = PRIOR_WEIGHT) -> ThresholdModel:
    """Censored maximum likelihood, then partially pooled category offsets."""
    usable = [o for o in observations if o.estimate > 0]
    if len(usable) < 12:
        # Not enough evidence to fit anything; fall back to "the estimate is the
        # threshold", which is what the frozen baseline already assumes.
        return ThresholdModel(a0=0.0, a1=1.0, sigma=1.0, n=len(usable))

    def negative_loglik(params: list[float]) -> float:
        a0, a1, log_sigma = params
        sigma = min(max(math.exp(log_sigma), MIN_SIGMA), MAX_SIGMA)
        return -sum(_interval_loglik(o, a0, a1, sigma) for o in usable)

    a0, a1, log_sigma = _nelder_mead(negative_loglik, [0.0, 1.0, math.log(1.0)])
    sigma = min(max(math.exp(log_sigma), MIN_SIGMA), MAX_SIGMA)

    # Category offsets: one extra free parameter at a time, then shrunk by count.
    offsets: dict[str, float] = {}
    by_category: dict[str, list[Observation]] = {}
    for o in usable:
        by_category.setdefault(o.category, []).append(o)
    for category, group in by_category.items():
        def group_negative(params: list[float]) -> float:
            return -sum(_interval_loglik(o, a0, a1, sigma, params[0]) for o in group)

        raw = _nelder_mead(group_negative, [0.0], step=0.3, iterations=120)[0]
        weight = len(group) / (len(group) + prior_weight)
        offsets[category] = max(-1.5, min(1.5, raw)) * weight

    return ThresholdModel(a0=a0, a1=a1, sigma=sigma, offsets=offsets, n=len(usable))


@dataclass
class FairnessCalibration:
    """Realised P(charge is fair) at each nominal posterior quantile.

    The model's nominal quantiles are only as good as its distributional
    assumption. What the optimiser actually needs is the *realised* frequency
    with which a charge placed at nominal quantile p turned out to be at or below
    the threshold on earlier rounds. Measuring that directly, chronologically, is
    the decision-relevant calibration; it needs no distributional faith.
    """

    grid: list[tuple[float, float]]   # (nominal p, realised P(fair))

    def realised(self, nominal_p: float) -> float:
        if not self.grid:
            return 1.0 - nominal_p
        best = min(self.grid, key=lambda pair: abs(pair[0] - nominal_p))
        return best[1]

    def quantile_for_fairness(self, target: float) -> float:
        """The nominal quantile whose realised fairness is closest to target."""
        if not self.grid:
            return 1.0 - target
        return min(self.grid, key=lambda pair: abs(pair[1] - target))[0]


def calibrate(model: ThresholdModel, observations: list[Observation],
              probs=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) -> FairnessCalibration:
    """Measure how often a charge at each nominal quantile really was fair.

    An observation counts as fair when the proven interval puts the threshold at
    or above the candidate, unfair when it puts it strictly below, and is skipped
    when the interval straddles the candidate and cannot decide.
    """
    grid = []
    for p in probs:
        fair = unfair = 0
        for o in observations:
            if o.estimate <= 0:
                continue
            candidate = model.quantile(o.estimate, o.category, p)
            if candidate <= o.t_low:
                fair += 1
            elif o.t_high < INF and candidate > o.t_high:
                unfair += 1
        total = fair + unfair
        grid.append((p, fair / total if total else 1.0 - p))
    return FairnessCalibration(grid=grid)
