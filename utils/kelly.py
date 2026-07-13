"""Kelly-criterion sizing helpers."""

from math import isfinite, log

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _finite_probability(win_probability: float) -> float:
    probability = float(win_probability)
    if not isfinite(probability) or not 0.0 < probability < 1.0:
        raise ValueError("win_probability must be finite and strictly between zero and one.")
    return probability


def _positive_net_odds(net_odds: float) -> float:
    odds = float(net_odds)
    if not isfinite(odds) or odds <= 0.0:
        raise ValueError("net_odds must be positive and finite.")
    return odds


def binary_kelly_fraction(win_probability: float, net_odds: float) -> float:
    """Return the growth-optimal wealth fraction for a binary bet.

    ``net_odds`` is the profit earned per unit staked on a win; the stake is
    lost on a loss. A negative result means the quoted side has a negative
    edge. This function reports the unconstrained analytical result rather
    than silently clipping it to a long-only betting policy.
    """

    probability = _finite_probability(win_probability)
    odds = _positive_net_odds(net_odds)
    return probability - (1.0 - probability) / odds


def binary_log_growth(
    fraction: float,
    win_probability: float,
    net_odds: float,
) -> float:
    """Return expected log wealth growth for one binary-bet round.

    The admissible interval is ``-1 / net_odds < fraction < 1`` so wealth
    remains positive after either outcome.
    """

    probability = _finite_probability(win_probability)
    odds = _positive_net_odds(net_odds)
    stake = float(fraction)
    if not isfinite(stake) or not -1.0 / odds < stake < 1.0:
        raise ValueError("fraction must keep wealth positive after every outcome.")
    return probability * log(1.0 + odds * stake) + (1.0 - probability) * log(1.0 - stake)


def continuous_kelly_fraction(expected_excess_return: float, variance: float) -> float:
    """Return the single-asset Kelly fraction under a diffusion approximation.

    Expected excess return and variance must use the same time horizon. The
    result is the unconstrained risky allocation, with the residual held at
    the risk-free rate; values above one imply leverage.
    """

    excess_return = float(expected_excess_return)
    return_variance = float(variance)
    if not isfinite(excess_return):
        raise ValueError("expected_excess_return must be finite.")
    if not isfinite(return_variance) or return_variance <= 0.0:
        raise ValueError("variance must be positive and finite.")
    return excess_return / return_variance


def _validated_continuous_inputs(
    expected_returns: ArrayLike,
    covariance: ArrayLike,
    risk_free_rate: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    means = np.asarray(expected_returns, dtype=float)
    matrix = np.asarray(covariance, dtype=float)
    rate = float(risk_free_rate)
    if means.ndim != 1 or means.size == 0 or not np.all(np.isfinite(means)):
        raise ValueError("expected_returns must be a non-empty finite vector.")
    if matrix.shape != (means.size, means.size):
        raise ValueError("covariance dimensions must match expected_returns.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("covariance must contain only finite values.")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError("covariance must be symmetric.")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError("covariance must be positive definite.") from error
    if not isfinite(rate):
        raise ValueError("risk_free_rate must be finite.")
    return means, matrix, rate


def kelly_portfolio_weights(
    expected_returns: ArrayLike,
    covariance: ArrayLike,
    risk_free_rate: float = 0.0,
) -> NDArray[np.float64]:
    """Return unconstrained multi-asset Kelly weights under a normal approximation.

    The solution is ``covariance^-1 @ expected_excess_returns``. Weights are
    fractions of wealth in each risky asset and therefore need not sum to one;
    the remainder is the risk-free allocation.
    """

    means, matrix, rate = _validated_continuous_inputs(
        expected_returns, covariance, risk_free_rate
    )
    return np.linalg.solve(matrix, means - rate)


def quadratic_log_growth(
    weights: ArrayLike,
    expected_returns: ArrayLike,
    covariance: ArrayLike,
    risk_free_rate: float = 0.0,
) -> float:
    """Return the diffusion approximation to expected portfolio log growth."""

    means, matrix, rate = _validated_continuous_inputs(
        expected_returns, covariance, risk_free_rate
    )
    allocations = np.asarray(weights, dtype=float)
    if allocations.shape != means.shape or not np.all(np.isfinite(allocations)):
        raise ValueError("weights must be a finite vector matching expected_returns.")
    excess_returns = means - rate
    return float(rate + allocations @ excess_returns - 0.5 * allocations @ matrix @ allocations)
