"""Monte Carlo estimators used by the option-pricing notebooks."""

from dataclasses import dataclass
from math import exp, sqrt
from typing import Literal, Sequence

import numpy as np
from numpy.typing import NDArray

from .black_scholes import EuropeanOptionInputs, OptionType, black_scholes_price

VarianceReduction = Literal["crude", "antithetic", "control"]


@dataclass(frozen=True, slots=True)
class MonteCarloEstimate:
    """A simulated price with a normal-approximation confidence interval."""

    price: float
    standard_error: float
    confidence_interval: tuple[float, float]
    paths: int
    independent_samples: int
    method: str


def _path_count(paths: int, minimum: int = 2) -> int:
    if isinstance(paths, bool) or not isinstance(paths, (int, np.integer)) or paths < minimum:
        raise ValueError(f"paths must be an integer of at least {minimum}.")
    return int(paths)


def _estimate(
    samples: NDArray[np.float64],
    *,
    paths: int,
    method: str,
) -> MonteCarloEstimate:
    if samples.ndim != 1 or samples.size < 2 or not np.all(np.isfinite(samples)):
        raise ValueError("samples must be a finite vector with at least two observations.")
    price = float(samples.mean())
    standard_error = float(samples.std(ddof=1) / sqrt(samples.size))
    half_width = 1.96 * standard_error
    return MonteCarloEstimate(
        price=price,
        standard_error=standard_error,
        confidence_interval=(price - half_width, price + half_width),
        paths=paths,
        independent_samples=int(samples.size),
        method=method,
    )


def _payoff(terminal_spot: NDArray[np.float64], strike: float, option_type: OptionType):
    if option_type == "call":
        return np.maximum(terminal_spot - strike, 0.0)
    if option_type == "put":
        return np.maximum(strike - terminal_spot, 0.0)
    raise ValueError("option_type must be 'call' or 'put'.")


def _gbm_terminal(inputs: EuropeanOptionInputs, normal_draws: NDArray[np.float64]):
    horizon = inputs.time_to_maturity
    drift = (
        inputs.risk_free_rate - inputs.dividend_yield - 0.5 * inputs.volatility**2
    ) * horizon
    diffusion = inputs.volatility * sqrt(horizon) * normal_draws
    return inputs.spot * np.exp(drift + diffusion)


def monte_carlo_european_price(
    inputs: EuropeanOptionInputs,
    option_type: OptionType = "call",
    *,
    paths: int = 100_000,
    seed: int | None = None,
    method: VarianceReduction = "crude",
) -> MonteCarloEstimate:
    """Price a European option under risk-neutral geometric Brownian motion.

    ``antithetic`` averages payoffs generated from paired normal draws ``z`` and
    ``-z``. ``control`` uses the discounted terminal stock as a control variate,
    whose expectation is the prepaid forward price.
    """

    count = _path_count(paths)
    rng = np.random.default_rng(seed)
    discount = exp(-inputs.risk_free_rate * inputs.time_to_maturity)

    if method == "antithetic":
        pairs = count // 2
        if pairs < 2:
            raise ValueError("antithetic estimation requires at least four paths.")
        normal_draws = rng.standard_normal(pairs)
        positive = discount * _payoff(
            _gbm_terminal(inputs, normal_draws), inputs.strike, option_type
        )
        negative = discount * _payoff(
            _gbm_terminal(inputs, -normal_draws), inputs.strike, option_type
        )
        effective_paths = 2 * pairs
        return _estimate(
            0.5 * (positive + negative),
            paths=effective_paths,
            method="antithetic",
        )

    normal_draws = rng.standard_normal(count)
    terminal_spot = _gbm_terminal(inputs, normal_draws)
    discounted_payoffs = discount * _payoff(terminal_spot, inputs.strike, option_type)

    if method == "crude":
        return _estimate(discounted_payoffs, paths=count, method="crude")
    if method == "control":
        discounted_terminal_spot = discount * terminal_spot
        known_mean = inputs.spot * exp(
            -inputs.dividend_yield * inputs.time_to_maturity
        )
        covariance = np.cov(discounted_payoffs, discounted_terminal_spot, ddof=1)
        control_coefficient = covariance[0, 1] / covariance[1, 1]
        adjusted_payoffs = discounted_payoffs - control_coefficient * (
            discounted_terminal_spot - known_mean
        )
        return _estimate(adjusted_payoffs, paths=count, method="control")
    raise ValueError("method must be 'crude', 'antithetic', or 'control'.")


def monte_carlo_discrete_dividend_call(
    inputs: EuropeanOptionInputs,
    dividend_times: Sequence[float],
    dividend_amounts: Sequence[float],
    *,
    paths: int = 100_000,
    seed: int | None = None,
    control_variate: bool = True,
) -> MonteCarloEstimate:
    """Price a European call when the stock pays fixed cash dividends.

    The stock follows risk-neutral GBM between ex-dividend dates. On each date,
    the cash amount is subtracted and the ex-dividend stock is floored at zero.
    When requested, the otherwise identical no-dividend call is used as Boyle's
    control variate and valued analytically with Black--Scholes.
    """

    count = _path_count(paths)
    if inputs.dividend_yield != 0.0:
        raise ValueError("dividend_yield must be zero when fixed cash dividends are supplied.")
    times = np.asarray(dividend_times, dtype=float)
    amounts = np.asarray(dividend_amounts, dtype=float)
    if times.ndim != 1 or amounts.ndim != 1 or times.size != amounts.size:
        raise ValueError("dividend_times and dividend_amounts must be matching vectors.")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(amounts)):
        raise ValueError("dividend schedules must contain only finite values.")
    if np.any(amounts < 0.0):
        raise ValueError("dividend amounts cannot be negative.")
    if times.size and (
        np.any(times <= 0.0)
        or np.any(times >= inputs.time_to_maturity)
        or np.any(np.diff(times) <= 0.0)
    ):
        raise ValueError("dividend times must be strictly increasing and inside the option life.")

    event_times = np.concatenate(([0.0], times, [inputs.time_to_maturity]))
    intervals = np.diff(event_times)
    rng = np.random.default_rng(seed)
    normal_draws = rng.standard_normal((count, intervals.size))
    stock = np.full(count, inputs.spot, dtype=float)
    no_dividend_stock = stock.copy()

    for index, interval in enumerate(intervals):
        growth = np.exp(
            (inputs.risk_free_rate - 0.5 * inputs.volatility**2) * interval
            + inputs.volatility * sqrt(interval) * normal_draws[:, index]
        )
        stock *= growth
        no_dividend_stock *= growth
        if index < amounts.size:
            stock = np.maximum(stock - amounts[index], 0.0)

    discount = exp(-inputs.risk_free_rate * inputs.time_to_maturity)
    discounted_payoffs = discount * np.maximum(stock - inputs.strike, 0.0)
    if not control_variate:
        return _estimate(discounted_payoffs, paths=count, method="crude-discrete-dividend")

    control_payoffs = discount * np.maximum(no_dividend_stock - inputs.strike, 0.0)
    known_control_price = black_scholes_price(inputs, "call")
    covariance = np.cov(discounted_payoffs, control_payoffs, ddof=1)
    control_coefficient = covariance[0, 1] / covariance[1, 1]
    adjusted_payoffs = discounted_payoffs - control_coefficient * (
        control_payoffs - known_control_price
    )
    return _estimate(
        adjusted_payoffs,
        paths=count,
        method="control-discrete-dividend",
    )
