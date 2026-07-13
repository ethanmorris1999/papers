import numpy as np
import pytest

from utils import (
    autocorrelation_adjusted_sharpe_ratio,
    estimate_sharpe_ratio,
    rolling_sharpe_ratio,
)


def test_estimate_sharpe_ratio_matches_arithmetic_definition() -> None:
    returns = np.array([0.01, 0.03, -0.02, 0.04, 0.02])
    risk_free_rate = 0.002

    estimate = estimate_sharpe_ratio(returns, risk_free_rate, periods_per_year=12)
    excess_returns = returns - risk_free_rate

    assert estimate.mean_return == pytest.approx(returns.mean())
    assert estimate.mean_risk_free_rate == pytest.approx(risk_free_rate)
    assert estimate.mean_excess_return == pytest.approx(excess_returns.mean())
    assert estimate.volatility == pytest.approx(excess_returns.std(ddof=1))
    assert estimate.sharpe_ratio == pytest.approx(
        np.sqrt(12) * excess_returns.mean() / excess_returns.std(ddof=1)
    )
    assert estimate.observations == len(returns)
    assert estimate.periods_per_year == 12


def test_time_varying_risk_free_rates_are_aligned_period_by_period() -> None:
    returns = np.array([0.015, 0.025, -0.005, 0.035])
    risk_free_rates = np.array([0.001, 0.002, 0.0015, 0.0025])

    estimate = estimate_sharpe_ratio(returns, risk_free_rates, periods_per_year=12)

    expected_excess_returns = returns - risk_free_rates
    assert estimate.mean_excess_return == pytest.approx(expected_excess_returns.mean())
    assert estimate.volatility == pytest.approx(expected_excess_returns.std(ddof=1))


def test_annualization_scales_by_square_root_of_periods() -> None:
    returns = np.array([-0.01, 0.01, 0.02, 0.03, 0.04])

    periodic = estimate_sharpe_ratio(returns, periods_per_year=1).sharpe_ratio
    annualized = estimate_sharpe_ratio(returns, periods_per_year=12).sharpe_ratio

    assert annualized == pytest.approx(np.sqrt(12) * periodic)


def test_rolling_sharpe_ratio_matches_direct_window_estimates() -> None:
    returns = np.array([0.01, -0.02, 0.04, 0.03, -0.01, 0.02])
    risk_free_rates = np.linspace(0.001, 0.002, len(returns))

    rolling = rolling_sharpe_ratio(
        returns,
        risk_free_rates,
        window=4,
        periods_per_year=12,
    )

    assert len(rolling) == 3
    for start, value in enumerate(rolling):
        direct = estimate_sharpe_ratio(
            returns[start : start + 4],
            risk_free_rates[start : start + 4],
            periods_per_year=12,
        ).sharpe_ratio
        assert value == pytest.approx(direct)


def test_positive_autocorrelation_reduces_adjusted_sharpe_ratio() -> None:
    rng = np.random.default_rng(1966)
    innovations = rng.normal(0.0, 0.02, 240)
    returns = np.empty_like(innovations)
    returns[0] = 0.01 + innovations[0]
    for index in range(1, len(returns)):
        returns[index] = 0.005 + 0.7 * returns[index - 1] + innovations[index]

    naive = estimate_sharpe_ratio(returns, periods_per_year=12).sharpe_ratio
    adjusted = autocorrelation_adjusted_sharpe_ratio(
        returns,
        periods_per_year=12,
        max_lag=3,
    )

    assert adjusted < naive


@pytest.mark.parametrize(
    "returns,risk_free_rate,match",
    [
        ([0.01], 0.0, "at least two"),
        ([0.01, np.nan, 0.02], 0.0, "finite"),
        ([0.01, 0.02, 0.03], [0.001, 0.002], "align"),
        ([0.01, 0.01, 0.01], 0.0, "positive volatility"),
    ],
)
def test_estimate_sharpe_ratio_rejects_invalid_returns(
    returns, risk_free_rate, match
) -> None:
    with pytest.raises(ValueError, match=match):
        estimate_sharpe_ratio(returns, risk_free_rate)


@pytest.mark.parametrize("periods_per_year", [0, -12, np.inf])
def test_estimate_sharpe_ratio_requires_valid_annualization(periods_per_year) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        estimate_sharpe_ratio([0.01, 0.02, 0.03], periods_per_year=periods_per_year)


@pytest.mark.parametrize("window", [1, 5, 2.5])
def test_rolling_sharpe_ratio_requires_valid_window(window) -> None:
    with pytest.raises(ValueError, match="window"):
        rolling_sharpe_ratio([0.01, -0.01, 0.02, 0.03], window=window)


@pytest.mark.parametrize(
    "periods_per_year,max_lag",
    [(12.5, 2), (0, 0), (12, -1), (12, 12), (12, 4)],
)
def test_adjusted_sharpe_requires_valid_lags(periods_per_year, max_lag) -> None:
    with pytest.raises(ValueError):
        autocorrelation_adjusted_sharpe_ratio(
            [0.01, -0.01, 0.02, 0.03],
            periods_per_year=periods_per_year,
            max_lag=max_lag,
        )
