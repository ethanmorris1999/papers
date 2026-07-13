import numpy as np
import pytest

from utils import capm_expected_return, estimate_capm, portfolio_beta, security_market_line


def test_capm_expected_return() -> None:
    assert capm_expected_return(1.2, 0.03, 0.08) == pytest.approx(0.09)


def test_security_market_line_anchors() -> None:
    expected = security_market_line(np.array([0.0, 1.0]), 0.025, 0.085)
    assert expected == pytest.approx([0.025, 0.085])


def test_portfolio_beta_is_weighted_average() -> None:
    assert portfolio_beta([0.25, 0.75], [0.4, 1.2]) == pytest.approx(1.0)


def test_estimate_capm_recovers_exact_regression() -> None:
    market = np.array([-0.04, -0.01, 0.00, 0.02, 0.05, 0.08])
    risk_free = 0.002
    alpha = 0.001
    beta = 1.4
    asset = risk_free + alpha + beta * (market - risk_free)

    estimate = estimate_capm(asset, market, risk_free)

    assert estimate.alpha == pytest.approx(alpha)
    assert estimate.beta == pytest.approx(beta)
    assert estimate.r_squared == pytest.approx(1.0)
    assert estimate.residual_standard_deviation == pytest.approx(0.0, abs=1e-16)
    assert estimate.observations == len(asset)


def test_estimate_capm_accepts_time_varying_risk_free_rates() -> None:
    market_excess = np.array([-0.03, -0.01, 0.01, 0.04, 0.06])
    risk_free = np.array([0.001, 0.001, 0.002, 0.002, 0.003])
    market = risk_free + market_excess
    asset = risk_free + 0.0005 + 0.8 * market_excess

    estimate = estimate_capm(asset, market, risk_free)

    assert estimate.alpha == pytest.approx(0.0005)
    assert estimate.beta == pytest.approx(0.8)


@pytest.mark.parametrize(
    "asset,market,risk_free",
    [
        ([0.01, 0.02], [0.01, 0.02], 0.0),
        ([0.01, 0.02, 0.03], [0.01, 0.02], 0.0),
        ([0.01, np.nan, 0.03], [0.01, 0.02, 0.03], 0.0),
        ([0.01, 0.02, 0.03], [0.02, 0.02, 0.02], 0.0),
    ],
)
def test_estimate_capm_rejects_invalid_inputs(asset, market, risk_free) -> None:
    with pytest.raises(ValueError):
        estimate_capm(asset, market, risk_free)


def test_portfolio_beta_requires_fully_invested_weights() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        portfolio_beta([0.4, 0.4], [0.8, 1.1])
