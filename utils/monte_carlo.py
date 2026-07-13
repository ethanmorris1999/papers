"""Monte Carlo pricing helpers for European vanilla options."""

from dataclasses import dataclass
from math import exp, isfinite, sqrt
from operator import index

import numpy as np
from scipy.stats import norm

from .black_scholes import EuropeanOptionInputs, OptionType


@dataclass(frozen=True, slots=True)
class MonteCarloEstimate:
    """A Monte Carlo price together with its sampling uncertainty.

    ``simulations`` counts terminal stock values. With antithetic variates,
    each pair is one independent observation, so ``independent_samples`` is
    half the number of simulations.
    """

    price: float
    standard_error: float
    confidence_interval: tuple[float, float]
    simulations: int
    independent_samples: int
    control_variate_coefficient: float | None = None


def _simulation_count(simulations: int, antithetic: bool) -> int:
    if isinstance(simulations, bool):
        raise ValueError("simulations must be an integer of at least two.")
    try:
        count = index(simulations)
    except TypeError as error:
        raise ValueError("simulations must be an integer of at least two.") from error
    if count < 2:
        raise ValueError("simulations must be an integer of at least two.")
    if antithetic and (count < 4 or count % 2):
        raise ValueError("antithetic simulations must be an even integer of at least four.")
    return count


def _payoff(terminal_prices: np.ndarray, strike: float, option_type: OptionType) -> np.ndarray:
    if option_type == "call":
        return np.maximum(terminal_prices - strike, 0.0)
    if option_type == "put":
        return np.maximum(strike - terminal_prices, 0.0)
    raise ValueError("option_type must be 'call' or 'put'.")


def monte_carlo_european_price(
    inputs: EuropeanOptionInputs,
    option_type: OptionType = "call",
    *,
    simulations: int = 100_000,
    seed: int | None = None,
    antithetic: bool = False,
    control_variate: bool = False,
    confidence_level: float = 0.95,
) -> MonteCarloEstimate:
    """Estimate a European option price under risk-neutral geometric Brownian motion.

    The estimator discounts the simulated terminal payoff. Antithetic variates
    average the payoffs produced by ``Z`` and ``-Z`` before calculating the
    standard error. The optional control variate uses the discounted terminal
    stock, whose risk-neutral expectation is ``S0 * exp(-qT)``.
    """

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")
    count = _simulation_count(simulations, antithetic)
    level = float(confidence_level)
    if not isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("confidence_level must be finite and strictly between zero and one.")

    rng = np.random.default_rng(seed)
    independent_samples = count // 2 if antithetic else count
    normal_draws = rng.standard_normal(independent_samples)
    if antithetic:
        normal_draws = np.column_stack((normal_draws, -normal_draws))

    horizon = inputs.time_to_maturity
    drift = (
        inputs.risk_free_rate
        - inputs.dividend_yield
        - 0.5 * inputs.volatility**2
    ) * horizon
    diffusion = inputs.volatility * sqrt(horizon) * normal_draws
    terminal_prices = inputs.spot * np.exp(drift + diffusion)

    discount_factor = exp(-inputs.risk_free_rate * horizon)
    discounted_payoffs = discount_factor * _payoff(
        terminal_prices, inputs.strike, option_type
    )
    discounted_terminal = discount_factor * terminal_prices
    if antithetic:
        discounted_payoffs = discounted_payoffs.mean(axis=1)
        discounted_terminal = discounted_terminal.mean(axis=1)

    coefficient = None
    observations = discounted_payoffs
    if control_variate:
        control_variance = float(np.var(discounted_terminal, ddof=1))
        covariance = float(np.cov(discounted_payoffs, discounted_terminal, ddof=1)[0, 1])
        coefficient = covariance / control_variance
        known_control_mean = inputs.spot * exp(-inputs.dividend_yield * horizon)
        observations = discounted_payoffs - coefficient * (
            discounted_terminal - known_control_mean
        )

    price = float(np.mean(observations))
    standard_error = float(np.std(observations, ddof=1) / sqrt(independent_samples))
    critical_value = float(norm.ppf(0.5 + level / 2.0))
    margin = critical_value * standard_error

    return MonteCarloEstimate(
        price=price,
        standard_error=standard_error,
        confidence_interval=(price - margin, price + margin),
        simulations=count,
        independent_samples=independent_samples,
        control_variate_coefficient=coefficient,
    )
