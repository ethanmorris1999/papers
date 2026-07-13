import numpy as np
import pytest

from utils import (
    EuropeanOptionInputs,
    black_scholes_price,
    monte_carlo_european_price,
)


@pytest.fixture
def textbook_inputs() -> EuropeanOptionInputs:
    return EuropeanOptionInputs(
        spot=100.0,
        strike=100.0,
        time_to_maturity=1.0,
        risk_free_rate=0.05,
        volatility=0.20,
        dividend_yield=0.01,
    )


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_confidence_interval_contains_black_scholes_price(
    textbook_inputs: EuropeanOptionInputs, option_type: str
) -> None:
    estimate = monte_carlo_european_price(
        textbook_inputs,
        option_type,
        simulations=100_000,
        seed=1977,
        antithetic=True,
    )
    benchmark = black_scholes_price(textbook_inputs, option_type)

    assert estimate.confidence_interval[0] < benchmark < estimate.confidence_interval[1]


def test_seed_makes_estimate_reproducible(textbook_inputs: EuropeanOptionInputs) -> None:
    first = monte_carlo_european_price(textbook_inputs, simulations=10_000, seed=42)
    second = monte_carlo_european_price(textbook_inputs, simulations=10_000, seed=42)

    assert first == second


def test_antithetic_pairs_are_counted_as_independent_samples(
    textbook_inputs: EuropeanOptionInputs,
) -> None:
    estimate = monte_carlo_european_price(
        textbook_inputs,
        simulations=20_000,
        seed=1977,
        antithetic=True,
    )

    assert estimate.simulations == 20_000
    assert estimate.independent_samples == 10_000


def test_variance_reduction_lowers_standard_error(
    textbook_inputs: EuropeanOptionInputs,
) -> None:
    plain = monte_carlo_european_price(
        textbook_inputs,
        simulations=40_000,
        seed=1977,
    )
    antithetic = monte_carlo_european_price(
        textbook_inputs,
        simulations=40_000,
        seed=1977,
        antithetic=True,
    )
    controlled = monte_carlo_european_price(
        textbook_inputs,
        simulations=40_000,
        seed=1977,
        antithetic=True,
        control_variate=True,
    )

    assert antithetic.standard_error < plain.standard_error
    assert controlled.standard_error < antithetic.standard_error
    assert controlled.control_variate_coefficient is not None


def test_confidence_level_changes_interval_not_estimate(
    textbook_inputs: EuropeanOptionInputs,
) -> None:
    narrow = monte_carlo_european_price(
        textbook_inputs, simulations=5_000, seed=7, confidence_level=0.90
    )
    wide = monte_carlo_european_price(
        textbook_inputs, simulations=5_000, seed=7, confidence_level=0.99
    )

    narrow_width = narrow.confidence_interval[1] - narrow.confidence_interval[0]
    wide_width = wide.confidence_interval[1] - wide.confidence_interval[0]
    assert narrow.price == wide.price
    assert narrow.standard_error == wide.standard_error
    assert wide_width > narrow_width


@pytest.mark.parametrize("simulations", [0, 1, 2.5, True])
def test_invalid_simulation_counts_are_rejected(
    textbook_inputs: EuropeanOptionInputs, simulations
) -> None:
    with pytest.raises(ValueError, match="simulations"):
        monte_carlo_european_price(textbook_inputs, simulations=simulations)


@pytest.mark.parametrize("simulations", [3, 5, 101])
def test_antithetic_sampling_requires_an_even_count(
    textbook_inputs: EuropeanOptionInputs, simulations: int
) -> None:
    with pytest.raises(ValueError, match="even"):
        monte_carlo_european_price(
            textbook_inputs, simulations=simulations, antithetic=True
        )


@pytest.mark.parametrize("confidence_level", [0.0, 1.0, np.nan])
def test_invalid_confidence_levels_are_rejected(
    textbook_inputs: EuropeanOptionInputs, confidence_level: float
) -> None:
    with pytest.raises(ValueError, match="confidence_level"):
        monte_carlo_european_price(
            textbook_inputs, simulations=100, confidence_level=confidence_level
        )


def test_invalid_option_type_is_rejected(textbook_inputs: EuropeanOptionInputs) -> None:
    with pytest.raises(ValueError, match="option_type"):
        monte_carlo_european_price(textbook_inputs, "straddle", simulations=100)
