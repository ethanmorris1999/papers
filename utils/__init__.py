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
from .markowitz import (
    PortfolioMoments,
    global_minimum_variance_weights,
    long_only_minimum_variance_weights,
    portfolio_moments,
    tangency_portfolio_weights,
    target_minimum_variance_weights,
)

__all__ = [
    "CAPMEstimate",
    "EuropeanOptionInputs",
    "FamaFrenchEstimate",
    "black_scholes_delta",
    "black_scholes_price",
    "capm_expected_return",
    "construct_smb_hml",
    "d1_d2",
    "estimate_capm",
    "estimate_fama_french",
    "fama_french_expected_return",
    "portfolio_beta",
    "security_market_line",
    "PortfolioMoments",
    "global_minimum_variance_weights",
    "long_only_minimum_variance_weights",
    "portfolio_moments",
    "tangency_portfolio_weights",
    "target_minimum_variance_weights",
]
