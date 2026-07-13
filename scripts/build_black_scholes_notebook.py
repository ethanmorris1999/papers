"""Build the reader-facing Black--Scholes tutorial notebook."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "papers" / "black-scholes" / "black_scholes_walkthrough.ipynb"


def markdown(source: str):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source: str):
    return nbf.v4.new_code_cell(source.strip())


notebook = nbf.v4.new_notebook()
notebook["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.11"},
}

notebook["cells"] = [
    markdown(
        r"""
# Black--Scholes: from no-arbitrage to an option price

## Goal

Derive the Black--Scholes partial differential equation (PDE) and its European option formula, apply it to a small numerical example, and explore how contract and market inputs move the price.

By the end, you should be able to explain why the stock's expected return disappears from the pricing equation, calculate a European call or put, and identify the model's assumptions and limits.

**Source:** Fischer Black and Myron Scholes, *The Pricing of Options and Corporate Liabilities* (1973), saved beside this notebook as `black-scholes-1973.pdf`. [Publisher DOI](https://doi.org/10.1086/260062).
"""
    ),
    markdown(
        r"""
## Setup

We use the shared implementation in `utils/black_scholes.py`, plus NumPy, Matplotlib, and ipywidgets. Run this notebook from the repository's `uv` environment:

```bash
uv sync
uv run jupyter lab
```

### Key assumptions

- The option is European: it can be exercised only at maturity.
- The underlying follows geometric Brownian motion with constant volatility.
- The continuously compounded risk-free rate and dividend yield are constant.
- Trading is continuous; assets are divisible; short selling is possible.
- There are no transaction costs, taxes, arbitrage opportunities, or liquidity constraints.

These assumptions make the derivation clean. Real markets exhibit volatility smiles, jumps, discrete hedging, changing rates, and trading costs, so model price is a benchmark rather than a promise.
"""
    ),
    code(
        """
from dataclasses import asdict
from math import exp

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

from utils import (
    EuropeanOptionInputs,
    black_scholes_delta,
    black_scholes_price,
    d1_d2,
)

plt.style.use("seaborn-v0_8-whitegrid")
"""
    ),
    markdown(
        r"""
## Steps

### 1. Model the stock

Let $S_t$ be the stock price. Under geometric Brownian motion,

$$
dS_t = \mu S_t\,dt + \sigma S_t\,dW_t,
$$

where $\mu$ is the stock's expected return, $\sigma>0$ is volatility, and $W_t$ is Brownian motion. For a non-dividend-paying stock, let the option value be a smooth function $V(S,t)$.

The central problem is that both $S$ and $V$ are exposed to the same random shock $dW_t$. If we combine them so that shock cancels over the next instant, the resulting position is locally riskless and must earn the risk-free rate in a no-arbitrage market.
"""
    ),
    markdown(
        r"""
### 2. Apply Itô's lemma

Because the option is a function of a stochastic process, the usual chain rule needs an extra curvature term. Itô's lemma gives

$$
dV = \left(\frac{\partial V}{\partial t}
    + \mu S\frac{\partial V}{\partial S}
    + \frac{1}{2}\sigma^2 S^2\frac{\partial^2 V}{\partial S^2}\right)dt
    + \sigma S\frac{\partial V}{\partial S}dW.
$$

The first derivative $\Delta=\partial V/\partial S$ is the option's **delta** and the second derivative $\Gamma=\partial^2 V/\partial S^2$ is its **gamma**. The $\tfrac12\sigma^2S^2\Gamma$ term captures the effect of curvature.
"""
    ),
    markdown(
        r"""
### 3. Delta hedge and impose no-arbitrage

Construct a self-financing portfolio with one option and $-\Delta$ shares:

$$
\Pi = V-\Delta S, \qquad \Delta=\frac{\partial V}{\partial S}.
$$

Substituting $dV$ and $dS$ makes the two $dW$ terms cancel. Over an instant, the portfolio is locally riskless:

$$
d\Pi = \left(\frac{\partial V}{\partial t}
    + \frac12\sigma^2S^2\frac{\partial^2V}{\partial S^2}\right)dt.
$$

No-arbitrage requires this position to earn the risk-free rate, $d\Pi=r\Pi\,dt$. Therefore

$$
\boxed{\frac{\partial V}{\partial t}
 + \frac12\sigma^2S^2\frac{\partial^2V}{\partial S^2}
 + rS\frac{\partial V}{\partial S} - rV = 0.}
$$

For a continuous dividend yield $q$, replace $rS\,V_S$ by $(r-q)S\,V_S$. Notice that $\mu$ vanished: once the stock-price risk is hedged, its expected return is irrelevant to the no-arbitrage price.
"""
    ),
    markdown(
        r"""
### 4. Move to the risk-neutral distribution

The PDE is equivalent to valuing the discounted payoff under a risk-neutral probability measure $\mathbb Q$. Under $\mathbb Q$, the stock earns $r-q$ rather than $\mu$:

$$
dS_t=(r-q)S_t\,dt+\sigma S_t\,dW_t^{\mathbb Q}.
$$

Integrating to maturity $T$ gives

$$
S_T=S_0\exp\left[\left(r-q-\frac12\sigma^2\right)T+\sigma\sqrt{T}Z\right],
\quad Z\sim N(0,1).
$$

For a European call with payoff $(S_T-K)^+$,

$$
C_0=e^{-rT}\mathbb E^{\mathbb Q}[(S_T-K)^+].
$$

Evaluating this lognormal expectation produces

$$
\begin{aligned}
d_1 &= \frac{\ln(S_0/K)+(r-q+\tfrac12\sigma^2)T}{\sigma\sqrt{T}},\\
d_2 &= d_1-\sigma\sqrt{T},\\
C_0 &= S_0e^{-qT}N(d_1)-Ke^{-rT}N(d_2),\\
P_0 &= Ke^{-rT}N(-d_2)-S_0e^{-qT}N(-d_1).
\end{aligned}
$$

$N(\cdot)$ is the standard normal cumulative distribution. The terms $N(d_1)$ and $N(d_2)$ arise from truncated lognormal expectations, not from assuming the option payoff itself is normal.
"""
    ),
    markdown(
        r"""
### 5. Price a simple contract

Consider a one-year European option on a stock at $100, with a $105 strike, 5% continuously compounded risk-free rate, 20% annual volatility, and no dividends.
"""
    ),
    code(
        """
example = EuropeanOptionInputs(
    spot=100.0,
    strike=105.0,
    time_to_maturity=1.0,
    risk_free_rate=0.05,
    volatility=0.20,
)

d1, d2 = d1_d2(example)
call_price = black_scholes_price(example, "call")
put_price = black_scholes_price(example, "put")
call_delta = black_scholes_delta(example, "call")

print("Inputs")
for name, value in asdict(example).items():
    print(f"  {name:>18}: {value:.4f}")
print()
print(f"d1={d1:.4f}, d2={d2:.4f}")
print(f"European call: ${call_price:.4f}")
print(f"European put:  ${put_price:.4f}")
print(f"Call delta:     {call_delta:.4f}")
"""
    ),
    markdown(
        r"""
The option value is not its current intrinsic value $\max(S_0-K,0)$. Time and uncertainty create **time value**: even though this call starts out of the money, there is a meaningful chance that it expires above the strike.
"""
    ),
    code(
        """
spot_grid = np.linspace(50, 150, 201)
call_curve = np.array(
    [
        black_scholes_price(
            EuropeanOptionInputs(
                spot=spot,
                strike=example.strike,
                time_to_maturity=example.time_to_maturity,
                risk_free_rate=example.risk_free_rate,
                volatility=example.volatility,
            ),
            "call",
        )
        for spot in spot_grid
    ]
)
intrinsic_curve = np.maximum(spot_grid - example.strike, 0)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(spot_grid, call_curve, label="Black--Scholes value", linewidth=2.5)
ax.plot(spot_grid, intrinsic_curve, "--", label="Intrinsic value at expiry")
ax.axvline(example.strike, color="black", alpha=0.35, label="Strike")
ax.scatter([example.spot], [call_price], color="tab:red", zorder=3, label="Example")
ax.set(title="European call value versus spot", xlabel="Spot price ($)", ylabel="Option value ($)")
ax.legend()
plt.show()
"""
    ),
    markdown(
        r"""
### 6. Explore interactively

Move the sliders to see how the price curve changes. The marker is the option's value at the selected spot; the dashed line is the payoff if expiry happened immediately. Try increasing volatility while holding everything else fixed, or shortening maturity toward zero.
"""
    ),
    code(
        """
def plot_option_explorer(spot, strike, maturity, rate, volatility, dividend_yield, option_type):
    selected = EuropeanOptionInputs(
        spot=spot,
        strike=strike,
        time_to_maturity=maturity,
        risk_free_rate=rate,
        volatility=volatility,
        dividend_yield=dividend_yield,
    )
    selected_price = black_scholes_price(selected, option_type)
    selected_delta = black_scholes_delta(selected, option_type)
    grid = np.linspace(max(1.0, 0.35 * strike), 1.75 * strike, 240)
    prices = [
        black_scholes_price(
            EuropeanOptionInputs(
                grid_spot, strike, maturity, rate, volatility, dividend_yield
            ),
            option_type,
        )
        for grid_spot in grid
    ]
    payoff = np.maximum(grid - strike, 0) if option_type == "call" else np.maximum(strike - grid, 0)

    display(
        Markdown(
            f"**{option_type.title()} value:** `${selected_price:,.3f}` &nbsp; "
            f"**Delta:** `{selected_delta:.3f}`"
        )
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(grid, prices, linewidth=2.5, label="Model value")
    ax.plot(grid, payoff, "--", label="Intrinsic value")
    ax.scatter([spot], [selected_price], color="tab:red", zorder=3, label="Selected contract")
    ax.axvline(strike, color="black", alpha=0.3, label="Strike")
    ax.set(
        title=f"European {option_type}: value versus spot",
        xlabel="Spot price ($)",
        ylabel="Option value ($)",
    )
    ax.legend()
    plt.show()


controls = {
    "spot": widgets.FloatSlider(value=100, min=40, max=180, step=1, description="Spot"),
    "strike": widgets.FloatSlider(value=105, min=40, max=180, step=1, description="Strike"),
    "maturity": widgets.FloatSlider(value=1, min=0.05, max=3, step=0.05, description="Years"),
    "rate": widgets.FloatSlider(value=0.05, min=-0.02, max=0.15, step=0.005, readout_format=".1%", description="Rate"),
    "volatility": widgets.FloatSlider(value=0.20, min=0.05, max=0.80, step=0.01, readout_format=".0%", description="Volatility"),
    "dividend_yield": widgets.FloatSlider(value=0, min=0, max=0.12, step=0.005, readout_format=".1%", description="Dividend"),
    "option_type": widgets.ToggleButtons(options=["call", "put"], description="Type"),
}

output = widgets.interactive_output(plot_option_explorer, controls)
display(widgets.VBox([widgets.HBox([controls["spot"], controls["strike"]]), widgets.HBox([controls["maturity"], controls["rate"]]), widgets.HBox([controls["volatility"], controls["dividend_yield"]]), controls["option_type"], output]))
"""
    ),
    markdown(
        r"""
## Checks

### 7. Reconcile call and put prices

European options with the same strike and maturity satisfy dividend-adjusted put--call parity:

$$
C-P=S_0e^{-qT}-Ke^{-rT}.
$$

This is a powerful implementation check because each side represents portfolios with the same terminal payoff.
"""
    ),
    code(
        """
left_side = call_price - put_price
right_side = example.spot * exp(-example.dividend_yield * example.time_to_maturity) - example.strike * exp(-example.risk_free_rate * example.time_to_maturity)
parity_error = left_side - right_side

print(f"Call - put:                   {left_side:.12f}")
print(f"Discounted spot - strike:     {right_side:.12f}")
print(f"Numerical parity error:       {parity_error:.2e}")
assert abs(parity_error) < 1e-12
"""
    ),
    markdown(
        r"""
### 8. Check economic bounds

For a European call, no-arbitrage implies

$$
\max(S_0e^{-qT}-Ke^{-rT},0)\le C_0\le S_0e^{-qT}.
$$

The lower bound is the discounted intrinsic relationship implied by parity; the upper bound follows because a right to buy the stock cannot be worth more than the stock itself.
"""
    ),
    code(
        """
call_lower_bound = max(
    example.spot * exp(-example.dividend_yield * example.time_to_maturity)
    - example.strike * exp(-example.risk_free_rate * example.time_to_maturity),
    0.0,
)
call_upper_bound = example.spot * exp(-example.dividend_yield * example.time_to_maturity)

print(f"Call bounds: ${call_lower_bound:.4f} <= ${call_price:.4f} <= ${call_upper_bound:.4f}")
assert call_lower_bound <= call_price <= call_upper_bound
"""
    ),
    markdown(
        r"""
## Next steps

- Compare the closed form with a binomial tree and Monte Carlo estimator.
- Differentiate the formula to derive gamma, vega, theta, and rho.
- Infer implied volatility from an observed option price.
- Replace constant volatility with a volatility surface or stochastic-volatility model.
- Study discrete delta hedging to see the practical effect of transaction costs and hedge frequency.

The important conceptual chain is: **shared randomness $\rightarrow$ delta hedge $\rightarrow$ locally riskless portfolio $\rightarrow$ no-arbitrage PDE $\rightarrow$ risk-neutral expectation $\rightarrow$ closed-form price.**
"""
    ),
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUTPUT)
print(f"Wrote {OUTPUT}")
