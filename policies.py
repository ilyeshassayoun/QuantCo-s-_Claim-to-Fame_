"""Candidate pricing policies.

A policy maps our per-line estimates to ``{index: (charge, acceptance_limit)}``.
Charge and acceptance limit are *separable* in the payoff -- our income depends
only on the charge and our reviewer cost only on the limit -- so the two are
built independently and combined at the end.

The economics each side is solving:

* Issuer.  A charge at or below the hidden threshold is paid by all 16
  opponents; above it, only the opponents whose own limit is higher pay, and
  only up to ``cap = max(2000, 4t)``.  Expected income is therefore
  ``16a*P(t>=a) + (accepting opponents)*min(a,cap)*P(t<a)``, which peaks at a
  high quantile of the threshold posterior.
* Reviewer.  Accepting a charge costs ``min(a, cap)`` when it is fraudulent and
  ``a`` when it is fair; rejecting a fair charge costs ``1.5a``.  Including a
  charge in the accepted set is therefore worth it exactly when
  ``0.5a*P(t>=a) > min(a,cap)*P(t<a)``, i.e. when ``P(t >= a) > 2/3``.  The
  optimal limit is the **one-third quantile of the threshold posterior**, not
  the central estimate.
"""

from __future__ import annotations

CHARGE_FRACTION = 0.90
LIMIT_FRACTION = 0.50


def _ref(est, index) -> float:
    e = est.get(index)
    return e.reference if (e and e.covered) else 0.0


def fractional(charge_fraction=CHARGE_FRACTION, limit_fraction=LIMIT_FRACTION):
    """The production family: both prices a fixed multiple of the estimate."""

    def policy(est, indices):
        out = {}
        for i in indices:
            ref = _ref(est, i)
            out[i] = (round(charge_fraction * ref, 2), round(limit_fraction * ref, 2))
        return out

    return policy


def capped_limit(charge_fraction=CHARGE_FRACTION, limit_fraction=LIMIT_FRACTION, exposure=None):
    """As above, but never expose more than ``exposure`` on a single line.

    Accepted fraudulent charges are extremely concentrated: the 25 largest
    payments are 42% of everything we have ever paid on fraud.  An absolute
    exposure ceiling truncates that tail without touching ordinary lines.
    """

    def policy(est, indices):
        out = {}
        for i in indices:
            ref = _ref(est, i)
            limit = limit_fraction * ref
            if exposure is not None:
                limit = min(limit, exposure)
            out[i] = (round(charge_fraction * ref, 2), round(limit, 2))
        return out

    return policy


def conservative_limit(charge_fraction=CHARGE_FRACTION, scale=1.0):
    """Limit built from the model's own lower estimate rather than its central one."""

    def policy(est, indices):
        out = {}
        for i in indices:
            e = est.get(i)
            ref = _ref(est, i)
            low = (e.conservative if (e and e.covered) else 0.0)
            out[i] = (round(charge_fraction * ref, 2), round(scale * low, 2))
        return out

    return policy


def banded_limit(quantiles, charge_fraction=CHARGE_FRACTION):
    """Limit = estimate x a one-third quantile calibrated per estimate-size band.

    ``quantiles`` is a list of ``(upper_bound, fraction)`` learned from earlier
    rounds only.
    """

    def policy(est, indices):
        out = {}
        for i in indices:
            ref = _ref(est, i)
            frac = quantiles[-1][1]
            for bound, q in quantiles:
                if ref < bound:
                    frac = q
                    break
            out[i] = (round(charge_fraction * ref, 2), round(frac * ref, 2))
        return out

    return policy
