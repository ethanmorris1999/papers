"""Markowitz mean--variance portfolio helpers."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize


@dataclass(frozen=True, slots=True)
class PortfolioMoments:
    """Expected return, variance, and volatility for a fully invested portfolio."""

    expected_return: float
    variance: float
    volatility: float


def _finite_vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a non-empty one-dimensional array of finite values.")
    return array


def _positive_definite_covariance(
    covariance: ArrayLike, number_of_assets: int | None = None
) -> NDArray[np.float64]:
    matrix = np.asarray(covariance, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("covariance must be a non-empty square matrix.")
    if number_of_assets is not None and matrix.shape != (number_of_assets, number_of_assets):
        raise ValueError("covariance dimensions must match the number of assets.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("covariance must contain only finite values.")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError("covariance must be symmetric.")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError("covariance must be positive definite.") from error
    return matrix


def portfolio_moments(
    weights: ArrayLike, expected_returns: ArrayLike, covariance: ArrayLike
) -> PortfolioMoments:
    """Return the mean and risk of a fully invested portfolio.

    Expected returns and covariance entries must use one common horizon and
    return convention. Negative weights are accepted because short-sale policy
    is a separate portfolio constraint.
    """

    weight_array = _finite_vector(weights, "weights")
    expected_return_array = _finite_vector(expected_returns, "expected_returns")
    if weight_array.shape != expected_return_array.shape:
        raise ValueError("weights and expected_returns must have the same length.")
    if not np.isclose(weight_array.sum(), 1.0, rtol=1e-9, atol=1e-10):
        raise ValueError("Portfolio weights must sum to one.")
    covariance_matrix = _positive_definite_covariance(covariance, weight_array.size)

    expected_return = float(weight_array @ expected_return_array)
    variance = float(weight_array @ covariance_matrix @ weight_array)
    if variance < 0 and np.isclose(variance, 0.0, atol=1e-14):
        variance = 0.0
    return PortfolioMoments(expected_return, variance, sqrt(variance))


def global_minimum_variance_weights(covariance: ArrayLike) -> NDArray[np.float64]:
    """Return fully invested global-minimum-variance weights.

    This closed form permits negative weights. Use
    :func:`long_only_minimum_variance_weights` when short sales are prohibited.
    """

    covariance_matrix = _positive_definite_covariance(covariance)
    ones = np.ones(covariance_matrix.shape[0])
    precision_times_ones = np.linalg.solve(covariance_matrix, ones)
    return precision_times_ones / float(ones @ precision_times_ones)


def target_minimum_variance_weights(
    expected_returns: ArrayLike, covariance: ArrayLike, target_return: float
) -> NDArray[np.float64]:
    """Return minimum-variance weights for a target expected return.

    The analytical solution enforces full investment and the target return but
    permits negative weights. Expected returns and covariance must use the same
    horizon.
    """

    expected_return_array = _finite_vector(expected_returns, "expected_returns")
    covariance_matrix = _positive_definite_covariance(covariance, expected_return_array.size)
    if not np.isfinite(target_return):
        raise ValueError("target_return must be finite.")

    ones = np.ones(expected_return_array.size)
    precision_times_ones = np.linalg.solve(covariance_matrix, ones)
    precision_times_returns = np.linalg.solve(covariance_matrix, expected_return_array)
    a = float(ones @ precision_times_ones)
    b = float(ones @ precision_times_returns)
    c = float(expected_return_array @ precision_times_returns)
    determinant = a * c - b**2
    scale = max(abs(a * c), abs(b**2), 1.0)
    if determinant <= np.finfo(float).eps * scale * 100:
        raise ValueError("expected_returns must not all imply the same frontier return.")

    return (
        (c - b * target_return) * precision_times_ones
        + (a * target_return - b) * precision_times_returns
    ) / determinant


def long_only_minimum_variance_weights(
    expected_returns: ArrayLike,
    covariance: ArrayLike,
    target_return: float | None = None,
) -> NDArray[np.float64]:
    """Return long-only global or target minimum-variance weights.

    When ``target_return`` is omitted, this solves for the long-only global
    minimum-variance portfolio. Otherwise it adds an equality constraint for
    the requested expected return. The target must lie between the smallest and
    largest asset expected returns.
    """

    expected_return_array = _finite_vector(expected_returns, "expected_returns")
    covariance_matrix = _positive_definite_covariance(covariance, expected_return_array.size)
    number_of_assets = expected_return_array.size
    constraints: list[dict[str, object]] = [
        {
            "type": "eq",
            "fun": lambda weights: float(weights.sum() - 1.0),
            "jac": lambda weights: np.ones_like(weights),
        }
    ]
    initial_weights = np.full(number_of_assets, 1.0 / number_of_assets)

    if target_return is not None:
        if not np.isfinite(target_return):
            raise ValueError("target_return must be finite.")
        minimum_return = float(expected_return_array.min())
        maximum_return = float(expected_return_array.max())
        tolerance = 1e-10 * max(abs(minimum_return), abs(maximum_return), 1.0)
        if target_return < minimum_return - tolerance or target_return > maximum_return + tolerance:
            raise ValueError(
                "A long-only target must lie within the assets' expected-return range."
            )

        low_index = int(np.argmin(expected_return_array))
        high_index = int(np.argmax(expected_return_array))
        return_range = maximum_return - minimum_return
        if return_range <= tolerance:
            if not np.isclose(target_return, minimum_return, rtol=1e-9, atol=tolerance):
                raise ValueError("The target cannot be formed from equal expected returns.")
        else:
            high_weight = (target_return - minimum_return) / return_range
            initial_weights = np.zeros(number_of_assets)
            initial_weights[low_index] = 1.0 - high_weight
            initial_weights[high_index] = high_weight

        constraints.append(
            {
                "type": "eq",
                "fun": lambda weights: float(weights @ expected_return_array - target_return),
                "jac": lambda weights: expected_return_array,
            }
        )

    result = minimize(
        fun=lambda weights: float(weights @ covariance_matrix @ weights),
        x0=initial_weights,
        jac=lambda weights: 2.0 * covariance_matrix @ weights,
        bounds=[(0.0, 1.0)] * number_of_assets,
        constraints=constraints,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 1_000},
    )
    if not result.success:
        raise ValueError(f"Long-only optimization failed: {result.message}")

    weights = np.asarray(result.x, dtype=float)
    weights[np.abs(weights) < 1e-12] = 0.0
    return weights / weights.sum()


def tangency_portfolio_weights(
    expected_returns: ArrayLike, covariance: ArrayLike, risk_free_rate: float
) -> NDArray[np.float64]:
    """Return maximum-Sharpe risky-asset weights for an unrestricted frontier.

    The solution permits short sales and assumes the tangency portfolio has a
    positive expected excess return.
    """

    expected_return_array = _finite_vector(expected_returns, "expected_returns")
    covariance_matrix = _positive_definite_covariance(covariance, expected_return_array.size)
    if not np.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite.")

    excess_returns = expected_return_array - risk_free_rate
    direction = np.linalg.solve(covariance_matrix, excess_returns)
    normalizer = float(direction.sum())
    tolerance = np.finfo(float).eps * max(float(np.linalg.norm(direction, ord=1)), 1.0) * 100
    if normalizer <= tolerance:
        raise ValueError("Inputs must imply a tangency portfolio with positive excess return.")
    return direction / normalizer
