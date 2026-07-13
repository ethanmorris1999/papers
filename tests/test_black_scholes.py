from math import exp

import pytest

from utils import EuropeanOptionInputs, black_scholes_delta, black_scholes_price


@pytest.fixture
def textbook_inputs() -> EuropeanOptionInputs:
    return EuropeanOptionInputs(
        spot=100.0,
        strike=100.0,
        time_to_maturity=1.0,
        risk_free_rate=0.05,
        volatility=0.20,
    )


def test_textbook_call_and_put_values(textbook_inputs: EuropeanOptionInputs) -> None:
    assert black_scholes_price(textbook_inputs, "call") == pytest.approx(10.4506, abs=1e-4)
    assert black_scholes_price(textbook_inputs, "put") == pytest.approx(5.5735, abs=1e-4)


def test_put_call_parity_with_dividends() -> None:
    inputs = EuropeanOptionInputs(
        spot=100,
        strike=105,
        time_to_maturity=1,
        risk_free_rate=0.05,
        volatility=0.2,
        dividend_yield=0.01,
    )
    call = black_scholes_price(inputs, "call")
    put = black_scholes_price(inputs, "put")
    parity = inputs.spot * exp(-inputs.dividend_yield) - inputs.strike * exp(-inputs.risk_free_rate)
    assert call - put == pytest.approx(parity)


def test_call_delta_is_between_zero_and_one(textbook_inputs: EuropeanOptionInputs) -> None:
    assert 0.0 < black_scholes_delta(textbook_inputs, "call") < 1.0


@pytest.mark.parametrize(
    "field,value",
    [("spot", 0), ("strike", -1), ("time_to_maturity", 0), ("volatility", 0)],
)
def test_invalid_positive_inputs_are_rejected(field: str, value: float) -> None:
    parameters = {
        "spot": 100.0,
        "strike": 100.0,
        "time_to_maturity": 1.0,
        "risk_free_rate": 0.05,
        "volatility": 0.2,
    }
    parameters[field] = value
    with pytest.raises(ValueError):
        EuropeanOptionInputs(**parameters)
