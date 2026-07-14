"""Shared utilities for the quantitative-finance paper notebooks."""

from .black_scholes import (
    EuropeanOptionInputs,
    black_scholes_delta,
    black_scholes_price,
    d1_d2,
)
from .capm import (
    CAPMEstimate,
    capm_expected_return,
    estimate_capm,
    portfolio_beta,
    security_market_line,
)
from .fama_french import (
    FamaFrenchEstimate,
    construct_smb_hml,
    estimate_fama_french,
    fama_french_expected_return,
)
from .kelly import (
    binary_kelly_fraction,
    binary_log_growth,
    continuous_kelly_fraction,
    kelly_portfolio_weights,
    quadratic_log_growth,
)
from .markowitz import (
    PortfolioMoments,
    global_minimum_variance_weights,
    long_only_minimum_variance_weights,
    portfolio_moments,
    tangency_portfolio_weights,
    target_minimum_variance_weights,
)
from .monte_carlo import (
    MonteCarloEstimate,
    monte_carlo_discrete_dividend_call,
    monte_carlo_european_price,
)
from .sharpe_ratio import (
    SharpeEstimate,
    autocorrelation_adjusted_sharpe_ratio,
    estimate_sharpe_ratio,
    rolling_sharpe_ratio,
)
from .value_at_risk import (
    ewma_covariance,
    expected_shortfall,
    historical_var,
    normal_var,
    portfolio_volatility,
    var_exceptions,
)

__all__ = [
    "CAPMEstimate",
    "EuropeanOptionInputs",
    "FamaFrenchEstimate",
    "MonteCarloEstimate",
    "SharpeEstimate",
    "autocorrelation_adjusted_sharpe_ratio",
    "binary_kelly_fraction",
    "binary_log_growth",
    "black_scholes_delta",
    "black_scholes_price",
    "capm_expected_return",
    "construct_smb_hml",
    "continuous_kelly_fraction",
    "d1_d2",
    "estimate_capm",
    "estimate_fama_french",
    "estimate_sharpe_ratio",
    "ewma_covariance",
    "expected_shortfall",
    "fama_french_expected_return",
    "kelly_portfolio_weights",
    "historical_var",
    "monte_carlo_discrete_dividend_call",
    "monte_carlo_european_price",
    "normal_var",
    "portfolio_beta",
    "portfolio_volatility",
    "quadratic_log_growth",
    "rolling_sharpe_ratio",
    "security_market_line",
    "PortfolioMoments",
    "global_minimum_variance_weights",
    "long_only_minimum_variance_weights",
    "portfolio_moments",
    "tangency_portfolio_weights",
    "target_minimum_variance_weights",
    "var_exceptions",
]
