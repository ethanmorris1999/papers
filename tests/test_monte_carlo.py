import pytest

from utils import (
    EuropeanOptionInputs,
    black_scholes_price,
    monte_carlo_discrete_dividend_call,
    monte_carlo_european_price,
)


@pytest.fixture
def option_inputs() -> EuropeanOptionInputs:
    return EuropeanOptionInputs(
        spot=100.0,
        strike=100.0,
        time_to_maturity=1.0,
        risk_free_rate=0.05,
        volatility=0.20,
    )


@pytest.mark.parametrize("method", ["crude", "antithetic", "control"])
def test_estimators_cover_black_scholes_value(
    option_inputs: EuropeanOptionInputs, method: str
) -> None:
    estimate = monte_carlo_european_price(
        option_inputs,
        paths=100_000,
        seed=1977,
        method=method,
    )
    exact = black_scholes_price(option_inputs, "call")

    assert estimate.price == pytest.approx(exact, abs=4 * estimate.standard_error)


def test_variance_reduction_lowers_standard_error(option_inputs: EuropeanOptionInputs) -> None:
    crude = monte_carlo_european_price(option_inputs, paths=50_000, seed=1977)
    antithetic = monte_carlo_european_price(
        option_inputs,
        paths=50_000,
        seed=1977,
        method="antithetic",
    )
    control = monte_carlo_european_price(
        option_inputs,
        paths=50_000,
        seed=1977,
        method="control",
    )

    assert antithetic.standard_error < crude.standard_error
    assert control.standard_error < antithetic.standard_error


def test_cash_dividend_reduces_call_value(option_inputs: EuropeanOptionInputs) -> None:
    estimate = monte_carlo_discrete_dividend_call(
        option_inputs,
        dividend_times=[0.25, 0.50, 0.75],
        dividend_amounts=[1.0, 1.0, 1.0],
        paths=100_000,
        seed=1977,
    )

    assert estimate.price < black_scholes_price(option_inputs, "call")
    assert estimate.standard_error < 0.01


@pytest.mark.parametrize(
    "paths,method",
    [(1, "crude"), (3, "antithetic"), (10.5, "control")],
)
def test_estimators_reject_invalid_path_counts(
    option_inputs: EuropeanOptionInputs, paths, method
) -> None:
    with pytest.raises(ValueError, match="paths"):
        monte_carlo_european_price(option_inputs, paths=paths, method=method)


def test_discrete_dividend_schedule_is_validated(option_inputs: EuropeanOptionInputs) -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        monte_carlo_discrete_dividend_call(
            option_inputs,
            dividend_times=[0.75, 0.50],
            dividend_amounts=[1.0, 1.0],
        )
