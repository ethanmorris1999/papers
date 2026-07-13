"""Build the reader-facing CAPM notebooks with nbformat."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "papers" / "capm"


def markdown(source: str):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source: str):
    return nbf.v4.new_code_cell(source.strip())


def notebook(cells):
    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
    )


walkthrough_cells = [
    markdown(
        r"""
# CAPM: from diversification to the Security Market Line

## Goal

Build the Capital Asset Pricing Model (CAPM) from its economic ingredients, calculate the
return implied by an asset's market beta, and distinguish systematic risk from diversifiable
risk.

By the end, you should be able to explain why only covariance with the market is priced,
interpret beta, use the Security Market Line (SML), and identify the model's assumptions and
limits.

**Source:** William F. Sharpe, *Capital Asset Prices: A Theory of Market Equilibrium Under
Conditions of Risk* (1964), saved beside this notebook as `sharpe-1964.pdf`.
[Publisher DOI](https://doi.org/10.1111/j.1540-6261.1964.tb02865.x).
"""
    ),
    markdown(
        r"""
## Setup

We use the shared implementation in `utils/capm.py`, plus NumPy, Matplotlib, and ipywidgets.
Run this notebook from the repository's `uv` environment:

```bash
uv sync
uv run jupyter nbclassic
```

### Key assumptions

- Investors choose portfolios using only expected return and return variance over one common
  horizon.
- Investors agree on expected returns, variances, and covariances.
- A risk-free asset exists, and investors can borrow or lend at that rate.
- Markets are frictionless: no taxes, transaction costs, short-sale restrictions, or indivisible
  assets.
- All relevant assets are tradable, and markets clear in equilibrium.

These strong assumptions make a one-factor benchmark possible. Real investors face different
beliefs, horizons, constraints, taxes, and costs; the true market portfolio is also unobservable.
"""
    ),
    code(
        """
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

from utils import capm_expected_return, portfolio_beta, security_market_line

plt.style.use("seaborn-v0_8-whitegrid")

BLUE = "#2563EB"
GOLD = "#D4A72C"
INK = "#1F2937"
GRAY = "#6B7280"
"""
    ),
    markdown(
        r"""
## Steps

### 1. Diversify away asset-specific risk

Write each asset's return as a market-related component plus an asset-specific shock:

$$
R_i = a_i + \beta_i R_M + \varepsilon_i.
$$

If the idiosyncratic shocks $\varepsilon_i$ are mutually independent with common volatility
$\sigma_\varepsilon$, an equal-weight portfolio of $N$ such assets has approximate variance

$$
\operatorname{Var}(R_P)
= \beta_P^2\sigma_M^2 + \frac{\sigma_\varepsilon^2}{N}.
$$

The second term shrinks as the number of holdings grows. The market term does not. In a
well-diversified portfolio, investors therefore need compensation for **systematic risk**, not
for risk that can be diversified at negligible cost.
"""
    ),
    code(
        """
number_of_assets = np.arange(1, 101)
market_volatility = 0.18
idiosyncratic_volatility = 0.30
portfolio_systematic_beta = 1.0

portfolio_volatility = np.sqrt(
    (portfolio_systematic_beta * market_volatility) ** 2
    + idiosyncratic_volatility**2 / number_of_assets
)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(number_of_assets, portfolio_volatility, color=BLUE, linewidth=2.5)
ax.axhline(
    market_volatility,
    color=INK,
    linestyle="--",
    label="Systematic-risk floor",
)
ax.set(
    title="Portfolio volatility as holdings increase",
    xlabel="Number of equally weighted assets",
    ylabel="Annual volatility",
)
ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
ax.legend()
fig.text(
    0.125,
    0.01,
    "Stylized independent idiosyncratic shocks; market volatility 18%, idiosyncratic volatility 30%.",
    color=GRAY,
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.05, 1, 1))
plt.show()
"""
    ),
    markdown(
        r"""
### 2. Measure systematic exposure with beta

Beta measures an asset's contribution to the risk of the market portfolio:

$$
\boxed{\beta_i = \frac{\operatorname{Cov}(R_i,R_M)}{\operatorname{Var}(R_M)}}.
$$

- $\beta=1$: the asset has the market's systematic exposure.
- $0<\beta<1$: it tends to move with the market, but less strongly.
- $\beta>1$: it amplifies market movements.
- $\beta<0$: it tends to offset market movements.

Beta is not volatility. A stock can have high idiosyncratic volatility but low beta if its
shocks have little covariance with the market.
"""
    ),
    markdown(
        r"""
### 3. Add a risk-free asset: the Capital Market Line

Combining a risk-free asset with the tangency portfolio creates a straight line in
expected-return/volatility space. In equilibrium, the tangency portfolio is the market
portfolio $M$:

$$
\mathbb E[R_P]
= R_f + \frac{\mathbb E[R_M]-R_f}{\sigma_M}\sigma_P.
$$

This **Capital Market Line (CML)** applies only to efficient portfolios. Its slope is the
market Sharpe ratio. Positions left of the market lend at the risk-free rate; positions right
of it borrow to lever the market portfolio under the model's assumptions.
"""
    ),
    code(
        """
risk_free_rate = 0.03
market_expected_return = 0.09
market_volatility = 0.18
market_sharpe_ratio = (market_expected_return - risk_free_rate) / market_volatility

volatility_grid = np.linspace(0, 0.36, 200)
cml_returns = risk_free_rate + market_sharpe_ratio * volatility_grid

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(volatility_grid, cml_returns, color=BLUE, linewidth=2.5, label="Capital Market Line")
ax.scatter(
    [0, market_volatility],
    [risk_free_rate, market_expected_return],
    color=[INK, GOLD],
    edgecolor=INK,
    zorder=3,
)
ax.annotate("Risk-free asset", (0, risk_free_rate), xytext=(0.02, 0.022))
ax.annotate("Market portfolio", (market_volatility, market_expected_return), xytext=(0.20, 0.08))
ax.set(
    title="Capital Market Line for efficient portfolios",
    xlabel="Annual volatility",
    ylabel="Expected annual return",
)
ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
ax.legend()
fig.text(
    0.125,
    0.01,
    "Illustration: risk-free rate 3%, market return 9%, market volatility 18%.",
    color=GRAY,
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.05, 1, 1))
plt.show()

print(f"Market Sharpe ratio: {market_sharpe_ratio:.3f}")
"""
    ),
    markdown(
        r"""
### 4. Impose market equilibrium: the Security Market Line

Every investor holds some combination of the risk-free asset and the same tangency portfolio.
For markets to clear, that common risky portfolio must aggregate to the market portfolio. An
asset's equilibrium expected excess return is then proportional to its contribution to market
risk:

$$
\boxed{\mathbb E[R_i]
= R_f + \beta_i\left(\mathbb E[R_M]-R_f\right).}
$$

This is the **Security Market Line**. Its intercept is $R_f$, and its slope is the market risk
premium $\mathbb E[R_M]-R_f$. Unlike the CML, the SML applies to individual assets and any
portfolio; its horizontal axis is beta, not total volatility.
"""
    ),
    code(
        """
asset_names = ["Defensive", "Low beta", "Market", "Aggressive", "High beta"]
asset_betas = np.array([-0.25, 0.5, 1.0, 1.4, 1.9])
implied_returns = security_market_line(asset_betas, risk_free_rate, market_expected_return)

print(f"{'Asset':<12} {'Beta':>7} {'CAPM return':>14}")
print("-" * 35)
for name, beta, expected_return in zip(asset_names, asset_betas, implied_returns, strict=True):
    print(f"{name:<12} {beta:>7.2f} {expected_return:>13.2%}")

beta_grid = np.linspace(-0.5, 2.2, 200)
sml_returns = security_market_line(beta_grid, risk_free_rate, market_expected_return)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(beta_grid, sml_returns, color=BLUE, linewidth=2.5, label="Security Market Line")
ax.scatter(asset_betas, implied_returns, color=GOLD, edgecolor=INK, zorder=3)
for name, beta, expected_return in zip(asset_names, asset_betas, implied_returns, strict=True):
    ax.annotate(name, (beta, expected_return), xytext=(5, 6), textcoords="offset points")
ax.axvline(0, color=GRAY, linewidth=1)
ax.set(
    title="Security Market Line",
    xlabel="Market beta",
    ylabel="CAPM-implied expected annual return",
)
ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
ax.legend()
fig.text(
    0.125,
    0.01,
    "Illustration: risk-free rate 3%; expected market return 9%.",
    color=GRAY,
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.05, 1, 1))
plt.show()
"""
    ),
    markdown(
        r"""
### 5. Price a portfolio's systematic risk

Because covariance is linear, portfolio beta is the weighted average of constituent betas:

$$
\beta_P = \sum_i w_i\beta_i.
$$

Suppose a fully invested portfolio holds 25% in a defensive asset with beta 0.4, 50% in the
market, and 25% in an aggressive asset with beta 1.6.
"""
    ),
    code(
        """
weights = np.array([0.25, 0.50, 0.25])
constituent_betas = np.array([0.4, 1.0, 1.6])

example_portfolio_beta = portfolio_beta(weights, constituent_betas)
example_portfolio_return = capm_expected_return(
    example_portfolio_beta,
    risk_free_rate,
    market_expected_return,
)

print(f"Portfolio beta:                 {example_portfolio_beta:.3f}")
print(f"CAPM-implied expected return:   {example_portfolio_return:.2%}")
"""
    ),
    markdown(
        r"""
### 6. Explore the Security Market Line interactively

Move beta to change systematic exposure. Then change the risk-free rate or market return to see
how the SML's intercept and slope move. The model requires an expected market return above the
risk-free rate for the usual upward-sloping line.
"""
    ),
    code(
        """
def plot_sml_explorer(beta, risk_free, market_return):
    selected_return = capm_expected_return(beta, risk_free, market_return)
    grid = np.linspace(-0.5, 2.5, 200)
    line = security_market_line(grid, risk_free, market_return)

    display(
        Markdown(
            f"**Selected beta:** `{beta:.2f}` &nbsp; "
            f"**CAPM-implied return:** `{selected_return:.2%}` &nbsp; "
            f"**Market premium:** `{market_return - risk_free:.2%}`"
        )
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(grid, line, color=BLUE, linewidth=2.5, label="Security Market Line")
    ax.scatter([beta], [selected_return], color=GOLD, edgecolor=INK, s=70, zorder=3)
    ax.axvline(0, color=GRAY, linewidth=1)
    ax.set(
        title="Interactive Security Market Line",
        xlabel="Market beta",
        ylabel="CAPM-implied expected annual return",
    )
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.legend()
    plt.show()


controls = {
    "beta": widgets.FloatSlider(value=1.0, min=-0.5, max=2.5, step=0.05, description="Beta"),
    "risk_free": widgets.FloatSlider(
        value=0.03,
        min=0.0,
        max=0.10,
        step=0.005,
        readout_format=".1%",
        description="Risk-free",
    ),
    "market_return": widgets.FloatSlider(
        value=0.09,
        min=0.02,
        max=0.20,
        step=0.005,
        readout_format=".1%",
        description="Market",
    ),
}

output = widgets.interactive_output(plot_sml_explorer, controls)
display(widgets.VBox([widgets.HBox(list(controls.values())), output]))
"""
    ),
    markdown(
        r"""
## Checks

### 7. Verify the SML anchors

The SML must pass through two equilibrium anchors:

- A zero-beta asset earns the risk-free rate.
- The market portfolio has beta one and earns the expected market return.

These identities catch unit errors and an incorrectly specified market premium.
"""
    ),
    code(
        """
zero_beta_return = capm_expected_return(0.0, risk_free_rate, market_expected_return)
market_beta_return = capm_expected_return(1.0, risk_free_rate, market_expected_return)

print(f"Zero-beta return: {zero_beta_return:.2%} (risk-free: {risk_free_rate:.2%})")
print(
    f"Beta-one return:  {market_beta_return:.2%} "
    f"(market: {market_expected_return:.2%})"
)

assert np.isclose(zero_beta_return, risk_free_rate)
assert np.isclose(market_beta_return, market_expected_return)
assert np.isclose(example_portfolio_beta, 1.0)
assert np.isclose(example_portfolio_return, market_expected_return)
"""
    ),
    markdown(
        r"""
### 8. Keep the CML and SML separate

| Feature | Capital Market Line | Security Market Line |
| --- | --- | --- |
| Horizontal axis | Total volatility $\sigma$ | Market beta $\beta$ |
| Applies to | Efficient portfolios only | Any asset or portfolio |
| Slope | Market Sharpe ratio | Market risk premium |
| Core question | Best expected return for total risk? | Expected return for systematic risk? |

Using total volatility on the SML is a category error: CAPM says diversifiable volatility is not
priced in equilibrium.
"""
    ),
    markdown(
        r"""
## Next steps

- Estimate beta and Jensen's alpha from historical excess returns.
- Quantify sampling uncertainty around beta rather than reporting only a point estimate.
- Examine rolling estimates to see whether beta is stable through time.
- Test how the result changes with the market proxy, return frequency, and sample window.
- Compare CAPM with multi-factor models when residuals retain systematic structure.

The important conceptual chain is: **diversification removes idiosyncratic risk $\rightarrow$
only covariance with the market remains priced $\rightarrow$ beta measures that covariance
$\rightarrow$ equilibrium expected returns lie on the Security Market Line.**
"""
    ),
]


next_steps_cells = [
    markdown(
        r"""
# CAPM next steps: estimation, uncertainty, instability, and omitted factors

## Goal

Turn the equilibrium equation into an empirical time-series regression, estimate beta and
Jensen's alpha, measure uncertainty, examine parameter instability, and diagnose one way CAPM
can miss priced structure.

The data are deterministic simulations, not claims about a real security. This keeps the
notebook reproducible and lets us compare estimates with known data-generating parameters.
"""
    ),
    markdown(
        r"""
## Setup

Run from the repository root with `uv run jupyter nbclassic`. This notebook uses the shared
`estimate_capm` function and SciPy for a confidence interval.

### Key assumptions

- Returns are aligned monthly simple returns, including distributions.
- The risk-free rate uses the same monthly horizon.
- Ordinary least squares includes an intercept and treats the market excess return as observed.
- Classical confidence intervals assume independent, homoskedastic residuals; financial returns
  often violate both conditions.
- Annualized alpha is descriptive here. It is not evidence of skill or a trading opportunity.
"""
    ),
    code(
        """
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from scipy import stats

from utils import estimate_capm

plt.style.use("seaborn-v0_8-whitegrid")

BLUE = "#2563EB"
GOLD = "#D4A72C"
INK = "#1F2937"
GRAY = "#6B7280"
"""
    ),
    markdown(
        r"""
## Steps

### 1. Generate a reproducible return history

The empirical CAPM regression is

$$
R_{i,t}-R_{f,t}=\alpha_i+\beta_i(R_{M,t}-R_{f,t})+\varepsilon_{i,t}.
$$

Under the model, $\alpha_i=0$. We simulate 15 years of monthly observations. The asset's true
beta shifts from 0.75 to 1.55 halfway through the sample, while its monthly alpha remains 0.05%.
This creates a deliberate stability problem for a single full-sample beta.
"""
    ),
    code(
        """
rng = np.random.default_rng(1964)
observations = 180
dates = np.arange(np.datetime64("2011-01"), np.datetime64("2026-01"), dtype="datetime64[M]")

monthly_risk_free_rate = (1.03 ** (1 / 12)) - 1
monthly_market_premium = (1.08 ** (1 / 12)) - 1
market_excess_returns = rng.normal(monthly_market_premium, 0.045, observations)
market_returns = monthly_risk_free_rate + market_excess_returns

true_monthly_alpha = 0.0005
true_beta = np.where(np.arange(observations) < observations // 2, 0.75, 1.55)
idiosyncratic_shocks = rng.normal(0.0, 0.035, observations)
asset_returns = (
    monthly_risk_free_rate
    + true_monthly_alpha
    + true_beta * market_excess_returns
    + idiosyncratic_shocks
)

print(f"Observations:                  {observations}")
print(f"Monthly risk-free rate:        {monthly_risk_free_rate:.3%}")
print(f"First/second-regime beta:      {true_beta[0]:.2f} / {true_beta[-1]:.2f}")
print(f"True monthly alpha:            {true_monthly_alpha:.3%}")
"""
    ),
    markdown(
        r"""
### 2. Estimate full-sample alpha and beta

OLS chooses the line that minimizes squared residuals. With an intercept,

$$
\hat\beta
= \frac{\sum_t(x_t-\bar x)(y_t-\bar y)}{\sum_t(x_t-\bar x)^2},
\qquad
\hat\alpha=\bar y-\hat\beta\bar x,
$$

where $x_t=R_{M,t}-R_{f,t}$ and $y_t=R_{i,t}-R_{f,t}$. $R^2$ is the share of the asset's
sample excess-return variation explained by this linear market relationship; it is not a return
forecast score.
"""
    ),
    code(
        """
full_sample_estimate = estimate_capm(
    asset_returns,
    market_returns,
    monthly_risk_free_rate,
)
annualized_alpha = (1 + full_sample_estimate.alpha) ** 12 - 1

print(f"Estimated monthly alpha:       {full_sample_estimate.alpha:.3%}")
print(f"Compounded annualized alpha:   {annualized_alpha:.2%}")
print(f"Estimated beta:                {full_sample_estimate.beta:.3f}")
print(f"R-squared:                     {full_sample_estimate.r_squared:.1%}")
print(
    "Residual monthly volatility: "
    f"{full_sample_estimate.residual_standard_deviation:.2%}"
)
"""
    ),
    code(
        """
asset_excess_returns = asset_returns - monthly_risk_free_rate
fitted_excess_returns = (
    full_sample_estimate.alpha + full_sample_estimate.beta * market_excess_returns
)
regression_grid = np.linspace(market_excess_returns.min(), market_excess_returns.max(), 200)

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.scatter(
    market_excess_returns,
    asset_excess_returns,
    s=26,
    facecolor="none",
    edgecolor=BLUE,
    alpha=0.65,
    label="Monthly observations",
)
ax.plot(
    regression_grid,
    full_sample_estimate.alpha + full_sample_estimate.beta * regression_grid,
    color=GOLD,
    linewidth=2.5,
    label="Full-sample OLS fit",
)
ax.axhline(0, color=GRAY, linewidth=1)
ax.axvline(0, color=GRAY, linewidth=1)
ax.set(
    title="Asset excess return versus market excess return",
    xlabel="Monthly market excess return",
    ylabel="Monthly asset excess return",
)
ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
ax.legend()
fig.text(
    0.125,
    0.01,
    "180 simulated monthly observations; beta changes halfway through the sample.",
    color=GRAY,
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.05, 1, 1))
plt.show()
"""
    ),
    markdown(
        r"""
### 3. Put uncertainty around beta

A point estimate hides sampling uncertainty. Under the classical OLS assumptions, the standard
error of beta is

$$
\operatorname{SE}(\hat\beta)
= \frac{s_\varepsilon}{\sqrt{\sum_t(x_t-\bar x)^2}}.
$$

We use a Student-$t$ critical value with $T-2$ degrees of freedom. Because the simulation has a
structural break, this textbook interval does not solve the more important model-instability
problem; it only quantifies uncertainty around one constant-beta specification.
"""
    ),
    code(
        """
centered_market = market_excess_returns - market_excess_returns.mean()
beta_standard_error = full_sample_estimate.residual_standard_deviation / np.sqrt(
    centered_market @ centered_market
)
degrees_of_freedom = observations - 2
t_critical = stats.t.ppf(0.975, degrees_of_freedom)
beta_confidence_interval = (
    full_sample_estimate.beta - t_critical * beta_standard_error,
    full_sample_estimate.beta + t_critical * beta_standard_error,
)

print(f"Beta standard error:           {beta_standard_error:.3f}")
print(
    "Classical 95% beta interval: "
    f"[{beta_confidence_interval[0]:.3f}, {beta_confidence_interval[1]:.3f}]"
)
"""
    ),
    markdown(
        r"""
### 4. Examine rolling beta

A rolling window trades one problem for another: it adapts to change, but each estimate uses less
data and is noisier. We estimate beta over trailing 36-month windows and compare it with the known
regime values used in the simulation.
"""
    ),
    code(
        """
rolling_window = 36
rolling_betas = []
rolling_dates = []
for end in range(rolling_window, observations + 1):
    start = end - rolling_window
    rolling_estimate = estimate_capm(
        asset_returns[start:end],
        market_returns[start:end],
        monthly_risk_free_rate,
    )
    rolling_betas.append(rolling_estimate.beta)
    rolling_dates.append(dates[end - 1])

rolling_betas = np.asarray(rolling_betas)

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(rolling_dates, rolling_betas, color=BLUE, linewidth=2.2, label="36-month estimate")
ax.plot(dates, true_beta, color=INK, linestyle="--", linewidth=1.8, label="True regime beta")
ax.axhline(
    full_sample_estimate.beta,
    color=GOLD,
    linestyle=":",
    linewidth=2,
    label="Full-sample estimate",
)
ax.set(title="Rolling CAPM beta", xlabel="Window end", ylabel="Beta")
ax.legend(ncol=3, loc="upper left")
fig.text(
    0.125,
    0.01,
    "Trailing 36-month OLS estimates from simulated monthly returns, January 2011–December 2025.",
    color=GRAY,
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.05, 1, 1))
plt.show()
"""
    ),
    markdown(
        r"""
### 5. Separate the time-series and cross-sectional tests

The regression above estimates one asset's beta through time. CAPM also makes a cross-sectional
prediction: assets with higher beta should have higher expected returns, with intercept $R_f$ and
slope equal to the market premium.

We simulate 30 assets with different fixed betas and zero true alpha. Their realized 15-year
average returns still scatter around the theoretical SML because finite samples contain
idiosyncratic noise. This is why plotting realized average returns directly on an SML is not a
clean test of expected returns.
"""
    ),
    code(
        """
number_of_assets = 30
cross_sectional_betas = np.linspace(0.3, 1.9, number_of_assets)
cross_sectional_shocks = rng.normal(0.0, 0.055, (number_of_assets, observations))
cross_sectional_returns = (
    monthly_risk_free_rate
    + cross_sectional_betas[:, None] * market_excess_returns
    + cross_sectional_shocks
)
realized_annual_excess_returns = 12 * (
    cross_sectional_returns.mean(axis=1) - monthly_risk_free_rate
)
theoretical_annual_excess_returns = 12 * cross_sectional_betas * monthly_market_premium

cross_section_design = np.column_stack([np.ones(number_of_assets), cross_sectional_betas])
cross_section_fit = np.linalg.lstsq(
    cross_section_design,
    realized_annual_excess_returns,
    rcond=None,
)[0]

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.scatter(
    cross_sectional_betas,
    realized_annual_excess_returns,
    facecolor="none",
    edgecolor=BLUE,
    s=48,
    label="Realized asset averages",
)
ax.plot(
    cross_sectional_betas,
    theoretical_annual_excess_returns,
    color=INK,
    linestyle="--",
    linewidth=2,
    label="Theoretical SML excess return",
)
ax.plot(
    cross_sectional_betas,
    cross_section_design @ cross_section_fit,
    color=GOLD,
    linewidth=2.2,
    label="Realized cross-sectional fit",
)
ax.axhline(0, color=GRAY, linewidth=1)
ax.set(
    title="Realized average excess return versus beta",
    xlabel="True market beta",
    ylabel="Annualized average excess return",
)
ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
ax.legend()
fig.text(
    0.125,
    0.01,
    "30 simulated assets over 180 months; all true alphas are zero.",
    color=GRAY,
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.05, 1, 1))
plt.show()

print(f"Theoretical annual SML slope: {12 * monthly_market_premium:.2%}")
print(f"Realized cross-section slope: {cross_section_fit[1]:.2%}")
print(f"Realized cross-section intercept (excess): {cross_section_fit[0]:.2%}")
"""
    ),
    markdown(
        r"""
### 6. Diagnose an omitted factor

A CAPM residual should not retain exposure to another systematic source of return. We simulate an
asset exposed to both the market and a stylized size factor with a positive mean. A market-only
regression can load some of the omitted factor premium into alpha. Adding the known factor should
reduce the intercept and improve fit.

This is an omitted-variable demonstration, not proof that any particular factor earns a premium
out of sample.
"""
    ),
    code(
        """
size_factor = rng.normal(0.0025, 0.03, observations)
factor_asset_returns = (
    monthly_risk_free_rate
    + 1.0 * market_excess_returns
    + 0.8 * size_factor
    + rng.normal(0.0, 0.025, observations)
)

market_only_estimate = estimate_capm(
    factor_asset_returns,
    market_returns,
    monthly_risk_free_rate,
)
factor_asset_excess = factor_asset_returns - monthly_risk_free_rate
two_factor_design = np.column_stack(
    [np.ones(observations), market_excess_returns, size_factor]
)
two_factor_coefficients = np.linalg.lstsq(
    two_factor_design,
    factor_asset_excess,
    rcond=None,
)[0]
two_factor_residuals = factor_asset_excess - two_factor_design @ two_factor_coefficients
two_factor_r_squared = 1 - (two_factor_residuals @ two_factor_residuals) / (
    (factor_asset_excess - factor_asset_excess.mean())
    @ (factor_asset_excess - factor_asset_excess.mean())
)

market_only_annual_alpha = (1 + market_only_estimate.alpha) ** 12 - 1
two_factor_annual_alpha = (1 + two_factor_coefficients[0]) ** 12 - 1

print("Market-only CAPM")
print(f"  annualized alpha: {market_only_annual_alpha:.2%}")
print(f"  market beta:      {market_only_estimate.beta:.3f}")
print(f"  R-squared:        {market_only_estimate.r_squared:.1%}")
print("Two-factor regression")
print(f"  annualized alpha: {two_factor_annual_alpha:.2%}")
print(f"  market loading:   {two_factor_coefficients[1]:.3f}")
print(f"  size loading:     {two_factor_coefficients[2]:.3f}")
print(f"  R-squared:        {two_factor_r_squared:.1%}")
"""
    ),
    code(
        """
market_only_residuals = factor_asset_excess - (
    market_only_estimate.alpha + market_only_estimate.beta * market_excess_returns
)
factor_grid = np.linspace(size_factor.min(), size_factor.max(), 200)
residual_factor_fit = np.polyfit(size_factor, market_only_residuals, 1)

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.scatter(
    size_factor,
    market_only_residuals,
    facecolor="none",
    edgecolor=BLUE,
    alpha=0.65,
    label="CAPM residuals",
)
ax.plot(
    factor_grid,
    np.polyval(residual_factor_fit, factor_grid),
    color=GOLD,
    linewidth=2.5,
    label="Residual-factor fit",
)
ax.axhline(0, color=GRAY, linewidth=1)
ax.axvline(0, color=GRAY, linewidth=1)
ax.set(
    title="Market-only residual versus omitted size factor",
    xlabel="Monthly size-factor return",
    ylabel="Monthly CAPM residual",
)
ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
ax.legend()
fig.text(
    0.125,
    0.01,
    "Simulated data; visible residual slope indicates omitted systematic structure.",
    color=GRAY,
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.05, 1, 1))
plt.show()
"""
    ),
    markdown(
        r"""
## Checks

### 7. Reconcile the estimates with known simulation inputs

Because the data-generating process is known, we can test directionally important claims:

- the first- and second-regime beta estimates should differ materially;
- the rolling series should contain one estimate per complete trailing window;
- the two-factor model should recover a positive size loading and explain more variation than
  market-only CAPM;
- market-only residuals should remain positively related to the omitted size factor.
"""
    ),
    code(
        """
first_regime_estimate = estimate_capm(
    asset_returns[: observations // 2],
    market_returns[: observations // 2],
    monthly_risk_free_rate,
)
second_regime_estimate = estimate_capm(
    asset_returns[observations // 2 :],
    market_returns[observations // 2 :],
    monthly_risk_free_rate,
)
residual_size_correlation = np.corrcoef(market_only_residuals, size_factor)[0, 1]

print(f"First-regime estimated beta:   {first_regime_estimate.beta:.3f}")
print(f"Second-regime estimated beta:  {second_regime_estimate.beta:.3f}")
print(f"CAPM residual/size correlation: {residual_size_correlation:.3f}")

assert second_regime_estimate.beta - first_regime_estimate.beta > 0.5
assert len(rolling_betas) == observations - rolling_window + 1
assert two_factor_coefficients[2] > 0.5
assert two_factor_r_squared > market_only_estimate.r_squared
assert residual_size_correlation > 0.5
"""
    ),
    markdown(
        r"""
## Takeaways

The cell below ties the summary to this notebook's executed simulation rather than hard-coding
results that could drift if parameters change.
"""
    ),
    code(
        """
display(
    Markdown(
        f'''
- The full-sample regression estimates beta at **{full_sample_estimate.beta:.2f}**, but the
  separate regimes estimate **{first_regime_estimate.beta:.2f}** and
  **{second_regime_estimate.beta:.2f}**. One constant beta hides the designed shift.
- Its classical 95% interval is **[{beta_confidence_interval[0]:.2f},
  {beta_confidence_interval[1]:.2f}]**. That interval addresses sampling error under the
  constant-beta model, not the structural break visible in rolling estimates.
- Even with zero true alpha across 30 assets, the realized cross-sectional SML slope is
  **{cross_section_fit[1]:.2%}** versus a theoretical **{12 * monthly_market_premium:.2%}**;
  finite-sample average returns are noisy proxies for expectations.
- In the omitted-factor example, adding the simulated size factor raises $R^2$ from
  **{market_only_estimate.r_squared:.1%}** to **{two_factor_r_squared:.1%}** and estimates its
  loading at **{two_factor_coefficients[2]:.2f}**.

For empirical work, beta is an estimate tied to a market proxy, frequency, and window—not a
timeless security characteristic. Inspect uncertainty, stability, and residual structure before
interpreting alpha or using CAPM as a benchmark.
'''
    )
)
"""
    ),
]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook(walkthrough_cells), OUTPUT_DIR / "capm_walkthrough.ipynb")
    nbf.write(notebook(next_steps_cells), OUTPUT_DIR / "capm_next_steps.ipynb")


if __name__ == "__main__":
    main()
