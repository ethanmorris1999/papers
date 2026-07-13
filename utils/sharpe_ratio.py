"""Sharpe-ratio estimation helpers."""

from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Integral
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True)
class SharpeEstimate:
    """Arithmetic return moments and their annualized Sharpe ratio."""

    mean_return: float
    mean_risk_free_rate: float
    mean_excess_return: float
    volatility: float
    sharpe_ratio: float
    observations: int
    periods_per_year: float


def _aligned_excess_returns(
    returns: ArrayLike,
    risk_free_rate: float | Sequence[float] | NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return_array = np.asarray(returns, dtype=float)
    if return_array.ndim != 1 or return_array.size < 2:
        raise ValueError("returns must be a one-dimensional array with at least two observations.")

    risk_free_array = np.asarray(risk_free_rate, dtype=float)
    try:
        aligned_risk_free = np.broadcast_to(risk_free_array, return_array.shape)
    except ValueError as error:
        raise ValueError("risk_free_rate must be scalar or align with returns.") from error

    if not np.all(np.isfinite(return_array)) or not np.all(np.isfinite(aligned_risk_free)):
        raise ValueError("returns and risk_free_rate must contain only finite values.")
    return return_array, np.asarray(aligned_risk_free, dtype=float)


def estimate_sharpe_ratio(
    returns: ArrayLike,
    risk_free_rate: float | Sequence[float] | NDArray[np.float64] = 0.0,
    *,
    periods_per_year: float = 1.0,
    ddof: int = 1,
) -> SharpeEstimate:
    """Estimate an annualized Sharpe ratio from periodic simple returns.

    The numerator is the arithmetic mean of period-by-period excess returns.
    The denominator is the sample standard deviation of those excess returns.
    ``returns`` and ``risk_free_rate`` must use the same frequency, and
    ``periods_per_year`` controls square-root-of-time annualization.
    """

    return_array, risk_free_array = _aligned_excess_returns(returns, risk_free_rate)
    if not isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive and finite.")
    if not isinstance(ddof, Integral) or isinstance(ddof, bool) or not 0 <= ddof < return_array.size:
        raise ValueError("ddof must be an integer from zero to observations minus one.")

    excess_returns = return_array - risk_free_array
    volatility = float(np.std(excess_returns, ddof=ddof))
    if volatility <= np.finfo(float).eps:
        raise ValueError("Excess returns must have positive volatility.")

    mean_excess_return = float(excess_returns.mean())
    return SharpeEstimate(
        mean_return=float(return_array.mean()),
        mean_risk_free_rate=float(risk_free_array.mean()),
        mean_excess_return=mean_excess_return,
        volatility=volatility,
        sharpe_ratio=sqrt(periods_per_year) * mean_excess_return / volatility,
        observations=return_array.size,
        periods_per_year=float(periods_per_year),
    )


def rolling_sharpe_ratio(
    returns: ArrayLike,
    risk_free_rate: float | Sequence[float] | NDArray[np.float64] = 0.0,
    *,
    window: int,
    periods_per_year: float = 1.0,
    ddof: int = 1,
) -> NDArray[np.float64]:
    """Return annualized Sharpe estimates for every complete rolling window."""

    return_array, risk_free_array = _aligned_excess_returns(returns, risk_free_rate)
    if not isinstance(window, Integral) or isinstance(window, bool) or not 2 <= window <= len(return_array):
        raise ValueError("window must be an integer from two through the number of observations.")

    return np.array(
        [
            estimate_sharpe_ratio(
                return_array[start : start + window],
                risk_free_array[start : start + window],
                periods_per_year=periods_per_year,
                ddof=ddof,
            ).sharpe_ratio
            for start in range(return_array.size - window + 1)
        ]
    )


def autocorrelation_adjusted_sharpe_ratio(
    returns: ArrayLike,
    risk_free_rate: float | Sequence[float] | NDArray[np.float64] = 0.0,
    *,
    periods_per_year: int,
    max_lag: int | None = None,
    ddof: int = 1,
) -> float:
    """Estimate an annualized Sharpe ratio adjusted for serial correlation.

    The adjustment uses the variance of a ``periods_per_year``-period return
    implied by sample autocorrelations. By default it includes all lags within
    that aggregation horizon; ``max_lag`` can truncate a noisy estimate.
    """

    return_array, risk_free_array = _aligned_excess_returns(returns, risk_free_rate)
    if (
        not isinstance(periods_per_year, Integral)
        or isinstance(periods_per_year, bool)
        or periods_per_year < 1
    ):
        raise ValueError("periods_per_year must be a positive integer for this adjustment.")
    if max_lag is None:
        max_lag = periods_per_year - 1
    if (
        not isinstance(max_lag, Integral)
        or isinstance(max_lag, bool)
        or not 0 <= max_lag < periods_per_year
        or max_lag >= return_array.size
    ):
        raise ValueError(
            "max_lag must be a non-negative integer below both periods_per_year and observations."
        )

    estimate = estimate_sharpe_ratio(
        return_array,
        risk_free_array,
        periods_per_year=periods_per_year,
        ddof=ddof,
    )
    excess_returns = return_array - risk_free_array
    centered_excess_returns = excess_returns - excess_returns.mean()
    sum_squares = float(centered_excess_returns @ centered_excess_returns)
    autocorrelations = np.array(
        [
            float(centered_excess_returns[lag:] @ centered_excess_returns[:-lag])
            / sum_squares
            for lag in range(1, max_lag + 1)
        ]
    )
    lags = np.arange(1, max_lag + 1)
    variance_multiplier = 1.0 + 2.0 * float(
        np.sum((1.0 - lags / periods_per_year) * autocorrelations)
    )
    if variance_multiplier <= np.finfo(float).eps:
        raise ValueError("Estimated autocorrelations imply a non-positive aggregate variance.")
    return estimate.sharpe_ratio / sqrt(variance_multiplier)
