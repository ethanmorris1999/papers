"""Capital Asset Pricing Model helpers."""

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True)
class CAPMEstimate:
    """OLS estimate of an asset's excess return on market excess return."""

    alpha: float
    beta: float
    r_squared: float
    residual_standard_deviation: float
    observations: int


def capm_expected_return(
    beta: float, risk_free_rate: float, market_expected_return: float
) -> float:
    """Return the CAPM-implied expected return for a given beta.

    All rates must use the same horizon and units (for example, annual decimals).
    """

    values = (beta, risk_free_rate, market_expected_return)
    if not all(isfinite(value) for value in values):
        raise ValueError("CAPM inputs must be finite.")
    return risk_free_rate + beta * (market_expected_return - risk_free_rate)


def security_market_line(
    betas: ArrayLike, risk_free_rate: float, market_expected_return: float
) -> NDArray[np.float64]:
    """Evaluate the Security Market Line for an array of betas."""

    beta_array = np.asarray(betas, dtype=float)
    if beta_array.ndim != 1 or not np.all(np.isfinite(beta_array)):
        raise ValueError("betas must be a one-dimensional array of finite values.")
    if not isfinite(risk_free_rate) or not isfinite(market_expected_return):
        raise ValueError("Rates must be finite.")
    return risk_free_rate + beta_array * (market_expected_return - risk_free_rate)


def portfolio_beta(weights: ArrayLike, betas: ArrayLike) -> float:
    """Return the weighted beta of a fully invested portfolio."""

    weight_array = np.asarray(weights, dtype=float)
    beta_array = np.asarray(betas, dtype=float)
    if weight_array.ndim != 1 or beta_array.ndim != 1:
        raise ValueError("weights and betas must be one-dimensional.")
    if weight_array.size == 0 or weight_array.shape != beta_array.shape:
        raise ValueError("weights and betas must have the same non-zero length.")
    if not np.all(np.isfinite(weight_array)) or not np.all(np.isfinite(beta_array)):
        raise ValueError("weights and betas must be finite.")
    if not np.isclose(weight_array.sum(), 1.0):
        raise ValueError("Portfolio weights must sum to one.")
    return float(weight_array @ beta_array)


def estimate_capm(
    asset_returns: ArrayLike,
    market_returns: ArrayLike,
    risk_free_rate: float | Sequence[float] | NDArray[np.float64] = 0.0,
) -> CAPMEstimate:
    """Estimate alpha and beta from periodic simple returns with ordinary least squares.

    The fitted regression is ``R_asset - R_f = alpha + beta * (R_market - R_f) + error``.
    Inputs must be aligned observations at one common frequency.
    """

    asset = np.asarray(asset_returns, dtype=float)
    market = np.asarray(market_returns, dtype=float)
    if asset.ndim != 1 or market.ndim != 1:
        raise ValueError("Return inputs must be one-dimensional.")
    if asset.shape != market.shape or asset.size < 3:
        raise ValueError("Return inputs must have the same length and at least three rows.")

    risk_free = np.asarray(risk_free_rate, dtype=float)
    try:
        risk_free = np.broadcast_to(risk_free, asset.shape)
    except ValueError as error:
        raise ValueError("risk_free_rate must be scalar or align with the returns.") from error

    if not (
        np.all(np.isfinite(asset))
        and np.all(np.isfinite(market))
        and np.all(np.isfinite(risk_free))
    ):
        raise ValueError("Returns and risk-free rates must be finite.")

    asset_excess = asset - risk_free
    market_excess = market - risk_free
    centered_market = market_excess - market_excess.mean()
    market_sum_squares = float(centered_market @ centered_market)
    if market_sum_squares <= np.finfo(float).eps:
        raise ValueError("Market excess returns must vary.")

    centered_asset = asset_excess - asset_excess.mean()
    beta = float(centered_market @ centered_asset / market_sum_squares)
    alpha = float(asset_excess.mean() - beta * market_excess.mean())
    residuals = asset_excess - (alpha + beta * market_excess)
    residual_sum_squares = float(residuals @ residuals)
    total_sum_squares = float(centered_asset @ centered_asset)
    r_squared = 1.0 - residual_sum_squares / total_sum_squares if total_sum_squares > 0 else 1.0
    residual_standard_deviation = sqrt(residual_sum_squares / (asset.size - 2))

    return CAPMEstimate(
        alpha=alpha,
        beta=beta,
        r_squared=r_squared,
        residual_standard_deviation=residual_standard_deviation,
        observations=asset.size,
    )
