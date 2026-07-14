import numpy as np
import pytest
from scipy.stats import norm

from utils import (
    ewma_covariance,
    expected_shortfall,
    historical_var,
    normal_var,
    portfolio_volatility,
    var_exceptions,
)


EXPOSURES = np.array([600_000.0, 400_000.0])
COVARIANCE = np.array([[0.02**2, 0.25 * 0.02 * 0.015], [0.25 * 0.02 * 0.015, 0.015**2]])


def test_portfolio_volatility_matches_matrix_formula() -> None:
    expected = np.sqrt(EXPOSURES @ COVARIANCE @ EXPOSURES)
    assert portfolio_volatility(EXPOSURES, COVARIANCE) == pytest.approx(expected)


def test_normal_var_uses_confidence_and_square_root_of_time() -> None:
    daily = normal_var(EXPOSURES, COVARIANCE, confidence=0.98)
    ten_day = normal_var(EXPOSURES, COVARIANCE, confidence=0.98, horizon_days=10)

    assert daily == pytest.approx(norm.ppf(0.98) * portfolio_volatility(EXPOSURES, COVARIANCE))
    assert ten_day == pytest.approx(np.sqrt(10) * daily)


def test_historical_var_and_expected_shortfall_use_loss_tail() -> None:
    pnl = np.array([-12.0, -8.0, -4.0, -1.0, 2.0, 3.0, 4.0, 5.0])

    value_at_risk = historical_var(pnl, confidence=0.75)
    shortfall = expected_shortfall(pnl, confidence=0.75)

    assert value_at_risk == pytest.approx(5.0)
    assert shortfall == pytest.approx(10.0)
    assert shortfall > value_at_risk


def test_ewma_gives_more_influence_to_a_recent_shock() -> None:
    calm_returns = np.full((20, 1), 0.01)
    old_shock = calm_returns.copy()
    old_shock[0, 0] = 0.10
    recent_shock = calm_returns.copy()
    recent_shock[-1, 0] = 0.10

    assert ewma_covariance(recent_shock)[0, 0] > ewma_covariance(old_shock)[0, 0]


def test_var_exceptions_apply_strict_loss_threshold() -> None:
    pnl = np.array([-11.0, -10.0, 2.0])
    forecasts = np.array([10.0, 10.0, 10.0])
    assert var_exceptions(pnl, forecasts).tolist() == [True, False, False]


@pytest.mark.parametrize(
    "confidence,horizon",
    [(0.50, 1), (1.0, 1), (0.99, 0), (0.99, 2.5)],
)
def test_normal_var_rejects_invalid_parameters(confidence, horizon) -> None:
    with pytest.raises(ValueError):
        normal_var(EXPOSURES, COVARIANCE, confidence=confidence, horizon_days=horizon)


def test_portfolio_volatility_rejects_non_psd_covariance() -> None:
    with pytest.raises(ValueError, match="positive semidefinite"):
        portfolio_volatility([1.0, 1.0], [[1.0, 2.0], [2.0, 1.0]])
