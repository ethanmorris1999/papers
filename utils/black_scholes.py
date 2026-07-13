"""Black--Scholes pricing helpers for European vanilla options."""

from dataclasses import dataclass
from math import exp, isfinite, log, sqrt
from typing import Literal

from scipy.stats import norm

OptionType = Literal["call", "put"]


@dataclass(frozen=True, slots=True)
class EuropeanOptionInputs:
    """Market and contract inputs for a European vanilla option.

    Rates, dividend yield, and volatility are continuously compounded decimals.
    Time to maturity is measured in years.
    """

    spot: float
    strike: float
    time_to_maturity: float
    risk_free_rate: float
    volatility: float
    dividend_yield: float = 0.0

    def __post_init__(self) -> None:
        values = (
            self.spot,
            self.strike,
            self.time_to_maturity,
            self.risk_free_rate,
            self.volatility,
            self.dividend_yield,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("All option inputs must be finite.")
        if self.spot <= 0 or self.strike <= 0:
            raise ValueError("Spot and strike must be positive.")
        if self.time_to_maturity <= 0:
            raise ValueError("Time to maturity must be positive.")
        if self.volatility <= 0:
            raise ValueError("Volatility must be positive.")


def d1_d2(inputs: EuropeanOptionInputs) -> tuple[float, float]:
    """Return the standard Black--Scholes d1 and d2 terms."""

    volatility_over_horizon = inputs.volatility * sqrt(inputs.time_to_maturity)
    d1 = (
        log(inputs.spot / inputs.strike)
        + (inputs.risk_free_rate - inputs.dividend_yield + 0.5 * inputs.volatility**2)
        * inputs.time_to_maturity
    ) / volatility_over_horizon
    return d1, d1 - volatility_over_horizon


def black_scholes_price(inputs: EuropeanOptionInputs, option_type: OptionType = "call") -> float:
    """Price a European call or put under Black--Scholes assumptions."""

    d1, d2 = d1_d2(inputs)
    discounted_spot = inputs.spot * exp(-inputs.dividend_yield * inputs.time_to_maturity)
    discounted_strike = inputs.strike * exp(-inputs.risk_free_rate * inputs.time_to_maturity)

    if option_type == "call":
        return discounted_spot * norm.cdf(d1) - discounted_strike * norm.cdf(d2)
    if option_type == "put":
        return discounted_strike * norm.cdf(-d2) - discounted_spot * norm.cdf(-d1)
    raise ValueError("option_type must be 'call' or 'put'.")


def black_scholes_delta(inputs: EuropeanOptionInputs, option_type: OptionType = "call") -> float:
    """Return the spot delta of a European call or put."""

    d1, _ = d1_d2(inputs)
    dividend_discount = exp(-inputs.dividend_yield * inputs.time_to_maturity)
    if option_type == "call":
        return dividend_discount * norm.cdf(d1)
    if option_type == "put":
        return dividend_discount * (norm.cdf(d1) - 1.0)
    raise ValueError("option_type must be 'call' or 'put'.")
