import numpy as np
import pytest

from utils import construct_smb_hml, estimate_fama_french, fama_french_expected_return


def test_fama_french_expected_return_adds_factor_premiums() -> None:
    expected_return = fama_french_expected_return(
        risk_free_rate=0.03,
        market_beta=1.1,
        smb_loading=0.4,
        hml_loading=-0.2,
        market_premium=0.06,
        smb_premium=0.025,
        hml_premium=0.035,
    )

    assert expected_return == pytest.approx(0.099)


def test_construct_smb_hml_matches_two_by_three_definitions() -> None:
    small_growth = np.array([0.03, 0.01])
    small_neutral = np.array([0.04, 0.02])
    small_value = np.array([0.05, 0.03])
    big_growth = np.array([0.01, 0.02])
    big_neutral = np.array([0.02, 0.03])
    big_value = np.array([0.03, 0.04])

    smb, hml = construct_smb_hml(
        small_growth,
        small_neutral,
        small_value,
        big_growth,
        big_neutral,
        big_value,
    )

    assert smb == pytest.approx([0.02, -0.01])
    assert hml == pytest.approx([0.02, 0.02])


def test_estimate_fama_french_recovers_exact_regression() -> None:
    market = np.array([-0.04, -0.01, 0.00, 0.02, 0.05, 0.08, -0.03, 0.04])
    smb = np.array([0.02, -0.03, 0.01, 0.04, -0.01, 0.03, -0.02, 0.00])
    hml = np.array([-0.01, 0.04, 0.02, -0.02, 0.03, 0.01, -0.03, 0.05])
    risk_free = 0.002
    alpha = 0.001
    asset = risk_free + alpha + 1.2 * market + 0.6 * smb - 0.4 * hml

    estimate = estimate_fama_french(asset, market, smb, hml, risk_free)

    assert estimate.alpha == pytest.approx(alpha)
    assert estimate.market_beta == pytest.approx(1.2)
    assert estimate.smb_loading == pytest.approx(0.6)
    assert estimate.hml_loading == pytest.approx(-0.4)
    assert estimate.r_squared == pytest.approx(1.0)
    assert estimate.adjusted_r_squared == pytest.approx(1.0)
    assert estimate.residual_standard_deviation == pytest.approx(0.0, abs=1e-15)
    assert estimate.observations == len(asset)


def test_estimate_fama_french_accepts_time_varying_risk_free_rates() -> None:
    market = np.array([-0.03, -0.01, 0.01, 0.04, 0.06, -0.02])
    smb = np.array([0.02, -0.01, 0.03, -0.02, 0.01, 0.04])
    hml = np.array([-0.01, 0.03, 0.02, -0.02, 0.04, 0.00])
    risk_free = np.array([0.001, 0.001, 0.002, 0.002, 0.003, 0.003])
    asset = risk_free + 0.0005 + 0.9 * market + 0.3 * smb + 0.2 * hml

    estimate = estimate_fama_french(asset, market, smb, hml, risk_free)

    assert estimate.alpha == pytest.approx(0.0005)
    assert estimate.market_beta == pytest.approx(0.9)
    assert estimate.smb_loading == pytest.approx(0.3)
    assert estimate.hml_loading == pytest.approx(0.2)


@pytest.mark.parametrize(
    "portfolio_returns",
    [
        ([0.01], [0.01], [0.01], [0.01], [0.01], [0.01, 0.02]),
        ([0.01], [0.01], [0.01], [0.01], [0.01], [np.nan]),
        ([[0.01]], [0.01], [0.01], [0.01], [0.01], [0.01]),
    ],
)
def test_construct_smb_hml_rejects_invalid_inputs(portfolio_returns) -> None:
    with pytest.raises(ValueError):
        construct_smb_hml(*portfolio_returns)


@pytest.mark.parametrize(
    "asset,market,smb,hml,risk_free",
    [
        ([0.01] * 4, [0.01] * 4, [0.01] * 4, [0.01] * 4, 0.0),
        ([0.01] * 5, [0.01] * 4, [0.01] * 5, [0.01] * 5, 0.0),
        ([0.01, 0.02, np.nan, 0.04, 0.05], [0.01] * 5, [0.02] * 5, [0.03] * 5, 0.0),
        ([0.01] * 5, [0.01] * 5, [0.02] * 5, [0.03] * 5, 0.0),
    ],
)
def test_estimate_fama_french_rejects_invalid_inputs(asset, market, smb, hml, risk_free) -> None:
    with pytest.raises(ValueError):
        estimate_fama_french(asset, market, smb, hml, risk_free)
