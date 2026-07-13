import numpy as np
import pytest

from utils import (
    binary_kelly_fraction,
    binary_log_growth,
    continuous_kelly_fraction,
    kelly_portfolio_weights,
    quadratic_log_growth,
)


EXPECTED_RETURNS = np.array([0.07, 0.10, 0.13])
COVARIANCE = np.array(
    [
        [0.0250, 0.0060, 0.0040],
        [0.0060, 0.0400, 0.0100],
        [0.0040, 0.0100, 0.0625],
    ]
)


def test_binary_kelly_fraction_matches_even_money_example() -> None:
    assert binary_kelly_fraction(0.60, 1.0) == pytest.approx(0.20)


def test_binary_kelly_fraction_reports_negative_edge() -> None:
    assert binary_kelly_fraction(0.40, 1.0) == pytest.approx(-0.20)


def test_binary_kelly_fraction_maximizes_expected_log_growth() -> None:
    optimum = binary_kelly_fraction(0.57, 1.5)
    nearby_fractions = optimum + np.array([-0.10, -0.01, 0.01, 0.10])

    optimum_growth = binary_log_growth(optimum, 0.57, 1.5)
    nearby_growth = [binary_log_growth(value, 0.57, 1.5) for value in nearby_fractions]

    assert all(optimum_growth > growth for growth in nearby_growth)


def test_continuous_kelly_fraction_is_excess_return_over_variance() -> None:
    assert continuous_kelly_fraction(0.08, 0.20**2) == pytest.approx(2.0)


def test_kelly_portfolio_weights_satisfy_first_order_condition() -> None:
    risk_free_rate = 0.02
    weights = kelly_portfolio_weights(EXPECTED_RETURNS, COVARIANCE, risk_free_rate)

    assert COVARIANCE @ weights == pytest.approx(EXPECTED_RETURNS - risk_free_rate)


def test_kelly_portfolio_maximizes_quadratic_growth_along_perturbations() -> None:
    risk_free_rate = 0.02
    weights = kelly_portfolio_weights(EXPECTED_RETURNS, COVARIANCE, risk_free_rate)
    optimum_growth = quadratic_log_growth(
        weights, EXPECTED_RETURNS, COVARIANCE, risk_free_rate
    )
    direction = np.array([0.5, -0.2, 0.3])

    perturbed_growth = [
        quadratic_log_growth(
            weights + scale * direction,
            EXPECTED_RETURNS,
            COVARIANCE,
            risk_free_rate,
        )
        for scale in (-0.5, -0.1, 0.1, 0.5)
    ]

    assert all(optimum_growth > growth for growth in perturbed_growth)


@pytest.mark.parametrize(
    "win_probability,net_odds,match",
    [
        (0.0, 1.0, "strictly between"),
        (1.0, 1.0, "strictly between"),
        (np.nan, 1.0, "finite"),
        (0.6, 0.0, "positive"),
        (0.6, np.inf, "finite"),
    ],
)
def test_binary_kelly_fraction_validates_inputs(win_probability, net_odds, match) -> None:
    with pytest.raises(ValueError, match=match):
        binary_kelly_fraction(win_probability, net_odds)


@pytest.mark.parametrize("fraction", [-1.0, 1.0, np.inf])
def test_binary_log_growth_requires_positive_wealth_in_every_state(fraction) -> None:
    with pytest.raises(ValueError, match="positive"):
        binary_log_growth(fraction, 0.6, 1.0)


@pytest.mark.parametrize("variance", [0.0, -0.04, np.inf])
def test_continuous_kelly_fraction_requires_positive_finite_variance(variance) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        continuous_kelly_fraction(0.08, variance)


@pytest.mark.parametrize(
    "covariance,match",
    [
        ([[0.04, 0.01]], "dimensions"),
        ([[0.04, 0.02], [0.01, 0.03]], "symmetric"),
        ([[0.04, 0.04], [0.04, 0.04]], "positive definite"),
    ],
)
def test_kelly_portfolio_rejects_invalid_covariance(covariance, match) -> None:
    with pytest.raises(ValueError, match=match):
        kelly_portfolio_weights([0.08, 0.10], covariance)


def test_quadratic_log_growth_requires_matching_weights() -> None:
    with pytest.raises(ValueError, match="matching"):
        quadratic_log_growth([0.5, 0.5], EXPECTED_RETURNS, COVARIANCE)
