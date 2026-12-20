"""Fixed-reference inverse price weighting on total-return observations."""

import math

import numpy as np


def validate_power(power):
    if isinstance(power, bool) or not isinstance(power, (int, float)) or not math.isfinite(power):
        raise ValueError("power must be a finite number")
    return float(power)


def validate_base_weights(weights):
    weights = np.asarray(weights, dtype=float)
    if (weights.ndim != 1 or not weights.size or not np.isfinite(weights).all()
            or (weights < 0).any() or not math.isclose(weights.sum(), 1.0, rel_tol=0, abs_tol=1e-10)):
        raise ValueError("base_weights must be finite, nonnegative and sum to 1")
    return weights / weights.sum()


def target_weights(log_relative, base_weights, power=-1.0):
    """Compute normalized weights from log(P / P0) for a fixed reference P0."""
    power = validate_power(power)
    base = validate_base_weights(base_weights)
    relative = np.asarray(log_relative, dtype=float)
    if relative.shape != base.shape or not np.isfinite(relative).all():
        raise ValueError("expected one finite log relative price per base weight")

    supported = base > 0
    relative = relative[supported]
    anchor = relative.max() if power >= 0 else relative.min()
    # Center before multiplication. Extreme negative scores can underflow to zero safely.
    with np.errstate(over="ignore", under="ignore"):
        scores = np.log(base[supported]) if power == 0 else (
            np.log(base[supported]) + power * (relative - anchor)
        )
        mass = np.exp(scores - scores.max())
    weights = np.zeros_like(base)
    weights[supported] = mass / mass.sum()
    return weights


def log_total_returns(prices, dividends, splits):
    """Build causal log total-return relatives from unadjusted closes and ex-date actions."""
    if (not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any()
            or not np.isfinite(splits.to_numpy()).all() or (splits <= 0).any().any()
            or not np.isfinite(dividends.to_numpy()).all() or (dividends < 0).any().any()):
        raise ValueError("total-return inputs require positive finite prices and splits and nonnegative finite dividends")
    with np.errstate(divide="ignore"):
        proceeds = np.logaddexp(np.log(prices) + np.log(splits), np.log(dividends))
    daily = proceeds - np.log(prices.shift())
    daily.iloc[0] = 0.0
    return daily.cumsum()
