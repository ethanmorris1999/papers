"""Fama--French three-factor model helpers."""

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True)
class FamaFrenchEstimate:
    """OLS estimate of an asset's excess return on the three stock factors."""

    alpha: float
    market_beta: float
    smb_loading: float
    hml_loading: float
    r_squared: float
    adjusted_r_squared: float
    residual_standard_deviation: float
    observations: int
    standard_errors: tuple[float, float, float, float]
    t_statistics: tuple[float, float, float, float]


def fama_french_expected_return(
    risk_free_rate: float,
    market_beta: float,
    smb_loading: float,
    hml_loading: float,
    market_premium: float,
    smb_premium: float,
    hml_premium: float,
) -> float:
    """Return the three-factor-model expected return for one common horizon.

    Rates and factor premiums must use the same units and horizon. The market
    premium is the expected market return minus the risk-free rate.
    """

    values = (
        risk_free_rate,
        market_beta,
        smb_loading,
        hml_loading,
        market_premium,
        smb_premium,
        hml_premium,
    )
    if not all(isfinite(value) for value in values):
        raise ValueError("Fama--French inputs must be finite.")
    return (
        risk_free_rate
        + market_beta * market_premium
        + smb_loading * smb_premium
        + hml_loading * hml_premium
    )


def construct_smb_hml(
    small_growth_returns: ArrayLike,
    small_neutral_returns: ArrayLike,
    small_value_returns: ArrayLike,
    big_growth_returns: ArrayLike,
    big_neutral_returns: ArrayLike,
    big_value_returns: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Construct SMB and HML returns from the six value-weighted 2x3 portfolios.

    ``SMB`` is the average of the three small-stock portfolios minus the average
    of the three big-stock portfolios. ``HML`` is the average of the two value
    portfolios minus the average of the two growth portfolios.
    """

    portfolios = tuple(
        np.asarray(returns, dtype=float)
        for returns in (
            small_growth_returns,
            small_neutral_returns,
            small_value_returns,
            big_growth_returns,
            big_neutral_returns,
            big_value_returns,
        )
    )
    first_shape = portfolios[0].shape
    if portfolios[0].ndim != 1 or portfolios[0].size == 0:
        raise ValueError("Portfolio returns must be non-empty one-dimensional arrays.")
    if any(portfolio.ndim != 1 or portfolio.shape != first_shape for portfolio in portfolios):
        raise ValueError("All six portfolio return arrays must have the same one-dimensional shape.")
    if not all(np.all(np.isfinite(portfolio)) for portfolio in portfolios):
        raise ValueError("Portfolio returns must be finite.")

    small_growth, small_neutral, small_value, big_growth, big_neutral, big_value = portfolios
    smb = (
        (small_growth + small_neutral + small_value) / 3
        - (big_growth + big_neutral + big_value) / 3
    )
    hml = (small_value + big_value) / 2 - (small_growth + big_growth) / 2
    return smb, hml


def estimate_fama_french(
    asset_returns: ArrayLike,
    market_excess_returns: ArrayLike,
    smb_returns: ArrayLike,
    hml_returns: ArrayLike,
    risk_free_rate: float | Sequence[float] | NDArray[np.float64] = 0.0,
) -> FamaFrenchEstimate:
    """Estimate a Fama--French three-factor time-series regression with OLS.

    The fitted model is ``R_i - R_f = alpha + beta_M (R_M - R_f) +
    beta_SMB SMB + beta_HML HML + error``. Inputs must be aligned observations
    at one common frequency. Standard errors use the classical homoskedastic OLS
    covariance estimator.
    """

    asset = np.asarray(asset_returns, dtype=float)
    market_excess = np.asarray(market_excess_returns, dtype=float)
    smb = np.asarray(smb_returns, dtype=float)
    hml = np.asarray(hml_returns, dtype=float)
    series = (asset, market_excess, smb, hml)

    if any(values.ndim != 1 for values in series):
        raise ValueError("Return inputs must be one-dimensional.")
    if asset.size < 5 or any(values.shape != asset.shape for values in series[1:]):
        raise ValueError("Return inputs must have the same length and at least five rows.")

    risk_free = np.asarray(risk_free_rate, dtype=float)
    try:
        risk_free = np.broadcast_to(risk_free, asset.shape)
    except ValueError as error:
        raise ValueError("risk_free_rate must be scalar or align with the returns.") from error

    if not all(np.all(np.isfinite(values)) for values in (*series, risk_free)):
        raise ValueError("Returns and risk-free rates must be finite.")

    asset_excess = asset - risk_free
    design = np.column_stack((np.ones(asset.size), market_excess, smb, hml))
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Factor returns must provide four linearly independent regression columns.")

    coefficients, _, _, _ = np.linalg.lstsq(design, asset_excess, rcond=None)
    fitted = design @ coefficients
    residuals = asset_excess - fitted
    residual_sum_squares = float(residuals @ residuals)
    centered_asset = asset_excess - asset_excess.mean()
    total_sum_squares = float(centered_asset @ centered_asset)
    r_squared = 1.0 - residual_sum_squares / total_sum_squares if total_sum_squares > 0 else 1.0

    parameter_count = design.shape[1]
    residual_variance = residual_sum_squares / (asset.size - parameter_count)
    covariance = residual_variance * np.linalg.inv(design.T @ design)
    standard_errors_array = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    t_statistics_array = np.divide(
        coefficients,
        standard_errors_array,
        out=np.full_like(coefficients, np.inf),
        where=standard_errors_array > np.finfo(float).eps,
    )
    adjusted_r_squared = 1.0 - (1.0 - r_squared) * (asset.size - 1) / (
        asset.size - parameter_count
    )

    return FamaFrenchEstimate(
        alpha=float(coefficients[0]),
        market_beta=float(coefficients[1]),
        smb_loading=float(coefficients[2]),
        hml_loading=float(coefficients[3]),
        r_squared=r_squared,
        adjusted_r_squared=adjusted_r_squared,
        residual_standard_deviation=sqrt(residual_variance),
        observations=asset.size,
        standard_errors=tuple(float(value) for value in standard_errors_array),
        t_statistics=tuple(float(value) for value in t_statistics_array),
    )
