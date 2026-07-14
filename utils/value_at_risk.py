"""Value-at-risk and expected-shortfall helpers."""

from math import isfinite, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm


def _confidence_level(confidence: float) -> float:
    level = float(confidence)
    if not isfinite(level) or not 0.5 < level < 1.0:
        raise ValueError("confidence must be finite and strictly between 0.5 and 1.")
    return level


def _finite_vector(values: ArrayLike, name: str, minimum: int = 1) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size < minimum or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite vector with at least {minimum} observations.")
    return array


def _covariance_matrix(covariance: ArrayLike, dimension: int) -> NDArray[np.float64]:
    matrix = np.asarray(covariance, dtype=float)
    if matrix.shape != (dimension, dimension):
        raise ValueError("covariance dimensions must match the portfolio exposures.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("covariance must contain only finite values.")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError("covariance must be symmetric.")
    if np.linalg.eigvalsh(matrix).min() < -1e-12:
        raise ValueError("covariance must be positive semidefinite.")
    return matrix


def portfolio_volatility(exposures: ArrayLike, covariance: ArrayLike) -> float:
    """Return the currency volatility of linear portfolio P/L."""

    positions = _finite_vector(exposures, "exposures")
    matrix = _covariance_matrix(covariance, positions.size)
    variance = float(positions @ matrix @ positions)
    return sqrt(max(variance, 0.0))


def normal_var(
    exposures: ArrayLike,
    covariance: ArrayLike,
    *,
    confidence: float = 0.99,
    horizon_days: int = 1,
    mean_returns: ArrayLike | None = None,
) -> float:
    """Return delta-normal VaR as a positive currency loss.

    Returns are assumed independent across days, so mean P/L scales with the
    horizon and volatility scales with its square root.
    """

    level = _confidence_level(confidence)
    if (
        isinstance(horizon_days, bool)
        or not isinstance(horizon_days, (int, np.integer))
        or horizon_days < 1
    ):
        raise ValueError("horizon_days must be a positive integer.")
    positions = _finite_vector(exposures, "exposures")
    daily_volatility = portfolio_volatility(positions, covariance)
    daily_mean = 0.0
    if mean_returns is not None:
        means = _finite_vector(mean_returns, "mean_returns")
        if means.shape != positions.shape:
            raise ValueError("mean_returns must match the portfolio exposures.")
        daily_mean = float(positions @ means)
    value = norm.ppf(level) * daily_volatility * sqrt(horizon_days) - daily_mean * horizon_days
    return max(float(value), 0.0)


def historical_var(profit_and_loss: ArrayLike, *, confidence: float = 0.99) -> float:
    """Return historical VaR from a sample of portfolio profits and losses."""

    level = _confidence_level(confidence)
    pnl = _finite_vector(profit_and_loss, "profit_and_loss", minimum=2)
    tail_quantile = float(np.quantile(pnl, 1.0 - level))
    return max(-tail_quantile, 0.0)


def expected_shortfall(profit_and_loss: ArrayLike, *, confidence: float = 0.99) -> float:
    """Return the average loss at or beyond the historical VaR threshold."""

    level = _confidence_level(confidence)
    pnl = _finite_vector(profit_and_loss, "profit_and_loss", minimum=2)
    tail_quantile = float(np.quantile(pnl, 1.0 - level))
    tail = pnl[pnl <= tail_quantile]
    return max(float(-tail.mean()), 0.0)


def ewma_covariance(returns: ArrayLike, *, decay: float = 0.94) -> NDArray[np.float64]:
    """Estimate a zero-mean EWMA covariance matrix from oldest to newest rows."""

    observations = np.asarray(returns, dtype=float)
    persistence = float(decay)
    if observations.ndim != 2 or observations.shape[0] < 2 or observations.shape[1] < 1:
        raise ValueError("returns must be a two-dimensional array with at least two rows.")
    if not np.all(np.isfinite(observations)):
        raise ValueError("returns must contain only finite values.")
    if not isfinite(persistence) or not 0.0 < persistence < 1.0:
        raise ValueError("decay must be finite and strictly between zero and one.")
    powers = np.arange(observations.shape[0] - 1, -1, -1)
    weights = persistence**powers
    weights /= weights.sum()
    return np.einsum("t,ti,tj->ij", weights, observations, observations)


def var_exceptions(profit_and_loss: ArrayLike, var_forecasts: ArrayLike) -> NDArray[np.bool_]:
    """Flag observations whose loss is strictly larger than the VaR forecast."""

    pnl = _finite_vector(profit_and_loss, "profit_and_loss")
    forecasts = _finite_vector(var_forecasts, "var_forecasts")
    if pnl.shape != forecasts.shape:
        raise ValueError("profit_and_loss and var_forecasts must align.")
    if np.any(forecasts < 0.0):
        raise ValueError("var_forecasts cannot be negative.")
    return pnl < -forecasts
