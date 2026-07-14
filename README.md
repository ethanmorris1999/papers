# Papers

A study repository for foundational quantitative-finance papers and reproducible Python walkthroughs. The worked topics are the Black--Scholes model, CAPM, the Kelly criterion, Markowitz mean--variance portfolio selection, the Sharpe ratio, Monte Carlo option pricing, the Fama--French three-factor model, and Value at Risk.

## Quick start

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run jupyter nbclassic
```

Open a notebook in any topic directory under `papers/`, then run its cells from top to bottom. The interactive controls work in the nbclassic frontend used by Juno Connect.

Run the checks with:

```bash
uv run pytest
uv run ruff check .
```

## Library

| Topic | Foundational reading | Local file | Source |
| --- | --- | --- | --- |
| Black--Scholes | Fischer Black and Myron Scholes (1973), *The Pricing of Options and Corporate Liabilities* | `papers/black-scholes/black-scholes-1973.pdf` | [Princeton-hosted scan](https://www.cs.princeton.edu/courses/archive/fall09/cos323/papers/black_scholes73.pdf), [DOI](https://doi.org/10.1086/260062) |
| CAPM | William F. Sharpe (1964), *Capital Asset Prices: A Theory of Market Equilibrium Under Conditions of Risk* | `papers/capm/sharpe-1964.pdf` | [Archived scan](https://r.jordan.im/download/investing/sharpe1964.pdf), [DOI](https://doi.org/10.1111/j.1540-6261.1964.tb02865.x) |
| Kelly criterion | John L. Kelly Jr. (1956), *A New Interpretation of Information Rate* | `papers/kelly-criterion/kelly-1956.pdf` | [Princeton-hosted scan](https://www.princeton.edu/~wbialek/rome/refs/kelly_56.pdf), [DOI](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x) |
| Sharpe ratio | William F. Sharpe (1966), *Mutual Fund Performance* | `papers/sharpe-ratio/sharpe-1966.pdf` | [Author-hosted reprint](https://web.stanford.edu/~wfsharpe/art/mfp.pdf), [DOI](https://doi.org/10.1086/294846) |
| Markowitz variance | Harry Markowitz (1952), *Portfolio Selection* | `papers/markowitz-variance/markowitz-1952.pdf` | [Berkeley-hosted scan](https://traders.berkeley.edu/papers/Markowitz.pdf), [DOI](https://doi.org/10.1111/j.1540-6261.1952.tb01525.x) |
| Monte Carlo pricing | Phelim P. Boyle (1977), *Options: A Monte Carlo Approach* | `papers/monte-carlo-pricing/boyle-1977.pdf` | [Archived scan](https://rybn.org/ANTI/ADMXI/documentation/ALGORITHM_DOCUMENTATION/HEIDIX/FINANCIAL_ECONOMETRICS/MONTE_CARLO/1976_Options_A_Monte_Carlo_Approach.pdf), [DOI](https://doi.org/10.1016/0304-405X(77)90005-8) |
| Fama--French model | Eugene F. Fama and Kenneth R. French (1993), *Common Risk Factors in the Returns on Stocks and Bonds* | `papers/fama-french-model/fama-french-1993.pdf` | [Duke-hosted scan](https://people.duke.edu/~charvey/Teaching/BA453_2004/FF_Common_risk.pdf), [DOI](https://doi.org/10.1016/0304-405X(93)90023-5) |
| Value at risk | Gregory P. Hopper (1996), *Value at Risk: A New Methodology for Measuring Portfolio Risk* | `papers/value-at-risk/hopper-1996.pdf` | [Federal Reserve Bank of Philadelphia PDF](https://www.philadelphiafed.org/-/media/frbp/assets/economy/articles/business-review/1996/july-august/brja96gh.pdf), [catalog entry](https://www.fedinprint.org/item/fedpbr/32146) |

The PDFs are included for personal study and retain their original notices. Check the publisher or host terms before redistributing them.

## Repository layout

```text
papers/
├── papers/                         # One directory per research topic
│   ├── black-scholes/
│   │   ├── black_scholes_walkthrough.ipynb
│   │   └── black_scholes_next_steps.ipynb
│   ├── capm/
│   │   ├── capm_walkthrough.ipynb
│   │   └── capm_next_steps.ipynb
│   ├── kelly-criterion/
│   │   ├── kelly_walkthrough.ipynb
│   │   └── kelly_next_steps.ipynb
│   ├── markowitz-variance/
│   │   ├── markowitz_walkthrough.ipynb
│   │   └── markowitz_next_steps.ipynb
│   ├── sharpe-ratio/
│   │   ├── sharpe_ratio_walkthrough.ipynb
│   │   └── sharpe_ratio_next_steps.ipynb
│   ├── monte-carlo-pricing/
│   │   ├── monte_carlo_walkthrough.ipynb
│   │   └── monte_carlo_next_steps.ipynb
│   ├── fama-french-model/
│   │   ├── fama_french_walkthrough.ipynb
│   │   └── fama_french_next_steps.ipynb
│   └── value-at-risk/
│       ├── value_at_risk_walkthrough.ipynb
│       └── value_at_risk_next_steps.ipynb
├── tests/                          # Fast checks for shared implementations
├── utils/                          # Reusable methods and data classes
├── pyproject.toml                  # Runtime and development dependencies
└── uv.lock                         # Reproducible dependency lockfile
```

## Black--Scholes notebooks

- `black_scholes_walkthrough.ipynb` starts from geometric Brownian motion, applies Itô's lemma, constructs the delta-hedged portfolio, derives the Black--Scholes PDE, and recovers the European call and put formulas through risk-neutral valuation. It then prices a simple contract, checks put--call parity, and provides interactive pricing controls.
- `black_scholes_next_steps.ipynb` compares the closed form with binomial and Monte Carlo prices, derives and verifies the Greeks, solves for implied volatility, explores volatility surfaces and Heston dynamics, and simulates discrete delta hedging with transaction costs.

## CAPM notebooks

- `capm_walkthrough.ipynb` develops the model from diversification and the market portfolio, distinguishes the Capital Market Line from the Security Market Line, prices systematic risk with beta, and includes an interactive SML.
- `capm_next_steps.ipynb` estimates beta and Jensen’s alpha from reproducible simulated returns, quantifies classical sampling uncertainty, explores rolling instability and cross-sectional noise, and diagnoses an omitted factor.

## Kelly criterion notebooks

- `kelly_walkthrough.ipynb` derives the growth-optimal fraction for a binary bet, contrasts expected wealth with expected log wealth, simulates underbetting and overbetting, introduces fractional Kelly, and extends the rule to continuous returns and multiple assets.
- `kelly_next_steps.ipynb` studies probability-estimation error, Bayesian shrinkage, fractional-Kelly robustness, finite-horizon drawdowns, correlated outcomes, and transaction costs.

## Markowitz notebooks

- `markowitz_walkthrough.ipynb` develops portfolio expected return and variance from asset means and covariances, shows how correlation governs diversification, maps the long-only attainable set, computes the efficient frontier, and includes an interactive target-return allocation.
- `markowitz_next_steps.ipynb` estimates inputs from reproducible simulated returns, measures plug-in and bootstrap instability, compares unrestricted and long-only portfolios, illustrates simple input shrinkage, and derives the tangency portfolio after adding a risk-free asset.

## Sharpe ratio notebooks

- `sharpe_ratio_walkthrough.ipynb` rebuilds Sharpe's reward-to-variability measure from periodic excess returns and total volatility, explains consistent annualization, compares stylized funds, demonstrates idealized leverage invariance, and includes an interactive capital-allocation-line explorer.
- `sharpe_ratio_next_steps.ipynb` bootstraps estimation uncertainty, examines rolling regimes, adjusts annualization for serial correlation, contrasts equal-Sharpe distributions with different tails and compound growth, and demonstrates multiple-testing selection bias.

## Fama--French notebooks

- `fama_french_walkthrough.ipynb` constructs SMB and HML from the six size/book-to-market portfolios, estimates market, size, and value exposures, compares the three-factor model with CAPM, decomposes an illustrative expected return, and includes an interactive factor-loading explorer.
- `fama_french_next_steps.ipynb` quantifies classical coefficient uncertainty, diagnoses omitted factors through CAPM residuals, tracks a simulated regime change with rolling regressions, reconciles average-return attribution, and compares factor-shock sensitivities across exposure regimes.

## Monte Carlo pricing notebooks

- `monte_carlo_walkthrough.ipynb` builds risk-neutral Monte Carlo pricing from discounted payoff expectations, measures square-root convergence, compares crude, antithetic, and control-variate estimators, reproduces Boyle's discrete-dividend example, and includes an interactive precision explorer.
- `monte_carlo_next_steps.ipynb` validates repeated-run convergence, maps variance-reduction efficiency across strikes, prices an arithmetic Asian call with a geometric control, simulates jump diffusion, and studies volatility uncertainty.

## Value at Risk notebooks

- `value_at_risk_walkthrough.ipynb` defines VaR with an explicit horizon and confidence level, compares constant and EWMA volatility, shows the role of covariance, contrasts delta-normal with full-revaluation option VaR, and includes an interactive horizon/correlation explorer.
- `value_at_risk_next_steps.ipynb` compares normal, EWMA, historical, and Student-t Monte Carlo estimates; adds expected shortfall; backtests rolling exceptions; and contrasts model VaR with illustrative stress and liquidity losses.

This repository is educational and does not provide investment advice.
