# finance-math

A modular, object-oriented Python library for core financial mathematics—covering interest rates, time value of money, annuities, cash-flow valuation, loan amortization, and derivatives pricing.

Built as a reusable, installable package (`pip install -e .`) inspired by **Maria Podgórska & Joanna Klimkowska's *Matematyka finansowa*** (PWN), with minimal dependencies (**NumPy** and **Pandas** only—no SciPy required) and strict input validation throughout.

---

## Why `finance-math`?

Instead of rewriting the same financial formulas across notebooks, dashboards, and ETL pipelines, `finance-math` separates **financial contracts** (immutable dataclasses) from **calculation engines** (polymorphic abstract base classes):

* **Consistent interfaces:** Swap `SimpleInterest`, `CompoundInterest`, `ContinuousInterest`, or `CommercialDiscount` into the same downstream function without changing calling code.
* **Vectorized math:** Core calculations run on NumPy arrays and export cleanly to Pandas DataFrames for Plotly, Streamlit, or database pipelines.
* **Zero silent failures:** Domain-specific exceptions (`RateValidationError`, `CashFlowValidationError`, `LoanValidationError`, `DerivativeValidationError`) catch invalid rates, impossible horizons, non-convergent perpetuities, and out-of-bounds probabilities immediately.
* **Real-world edge cases handled:** Supports zero and negative discount rates (`XNPV`/`XIRR`), the $r = g$ growing annuity limit, zero-interest loans, and $T = 0$ / $\sigma = 0$ option boundaries.

---

## Project Structure

```text
finance-math/
├── pyproject.toml
├── requirements.txt
├── README.md
├── src/
│   └── finance_math/
│       ├── __init__.py
│       ├── rates.py          # Ch. 1–3: Day-count, interest regimes, rate conversions
│       ├── cashflows.py      # Ch. 4–5 & 7: TVM, NPV/IRR, XNPV/XIRR, duration, annuities
│       ├── loans.py          # Ch. 6: Amortization schedules (annuity, decreasing, bullet, balloon)
│       └── derivatives.py    # Ch. 9: Forwards, Black–Scholes–Merton, Greeks, IV, CRR binomial tree
└── tests/
    ├── test_rates.py
    ├── test_cashflows.py
    ├── test_loans.py
    └── test_derivatives.py
```

---

## Installation

Clone the repository and install it in editable mode so you can import `finance_math` from any Python environment or downstream project:

```bash
git clone https://github.com/oliszymanski/financial-math.git
cd financial-math
pip install -e .
```

**Requirements:** Python 3.12+ recommended, `numpy`, `pandas` (and `pytest` to run the test suite).

---

## Modules Overview

### 1. Interest Rates & Discounting (`finance_math.rates`)
Covers simple interest, commercial discount, periodic/mixed compounding, continuous compounding, and rate conversions:

* **`DayCountConvention` (`Enum`):** Converts two calendar dates into a year fraction $t$ using `ACT/365`, `ACT/360`, or European `30/360`.
* **`InterestRegime` (`ABC`):** Shared contract exposing `.accumulation_factor()`, `.discount_factor()`, `.future_value()`, `.present_value()`, `.interest_earned()`, and `.effective_annual_rate()` for both scalars and NumPy arrays.
  * `SimpleInterest(annual_rate)` — $A(t) = 1 + r \cdot t$
  * `CommercialDiscount(discount_rate)` — $PV = FV (1 - d \cdot t)$ for T-bills and commercial paper
  * `CompoundInterest(nominal_rate, compounding_per_year=1, simple_for_fractional_period=False)` — periodic compounding with optional mixed simple interest on fractional remainders
  * `ContinuousInterest(continuous_rate)` — $A(t) = e^{r_c \cdot t}$
* **`RateConverter`:** Stateless utilities for `discount_to_simple_interest`, `simple_interest_to_discount`, `nominal_to_effective`, `effective_to_nominal`, `effective_to_continuous`, `continuous_to_effective`, `real_rate` (exact Fisher equation), `average_simple_rate`, and `average_compound_rate`.

### 2. Cash Flows, Valuation & Annuities (`finance_math.cashflows`)
Covers time value of money, capital budgeting, fixed-income sensitivity, and constant/growing/perpetual annuities:

* **`CashFlowStream`:** Period-indexed cash flows with `.present_value(regime)`, `.future_value(regime)`, `.npv()`, `.irr()` (bracketed bisection), `.macaulay_duration()`, `.modified_duration()`, `.payback_period()`, and `.to_dataframe()`.
* **`DatedCashFlowStream`:** Irregularly dated cash flows using any `DayCountConvention`. Computes `.xnpv()` (safely supporting $r \le 0$) and `.xirr()` with customizable brackets to isolate multiple roots on non-conventional cash flows.
* **`BaseAnnuity` (`ABC`)** with `PaymentTiming.ORDINARY` (*z dołu*) and `PaymentTiming.DUE` (*z góry*):
  * `LevelAnnuity` — finite constant payments (`.to_cash_flow_stream()` converts directly to a `CashFlowStream`)
  * `GrowingAnnuity` — finite payments growing at rate $g$ (uses L'Hôpital's limit when $r = g$)
  * `Perpetuity` — infinite constant or growing stream (Gordon model, enforces $r > g$)

### 3. Loan Amortization (`finance_math.loans`)
Models standard repayment structures around a validated `LoanSpec(principal, annual_rate, term_periods, payments_per_year=12)`:

* **`BaseLoan` (`ABC`):** Uniform contract returning a standardized 6-column Pandas DataFrame (`period`, `opening_balance`, `installment`, `principal`, `interest`, `closing_balance`), plus `.total_interest()`, `.total_payment()`, `.first_installment()`, `.effective_annual_rate()`, and `.to_cash_flow_stream()`.
  * `AnnuityLoan` — equal total installments (*rata stała / annuitetowa*)
  * `EqualPrincipalLoan` — constant principal repayment (*rata malejąca*)
  * `InterestOnlyLoan` — interest each period, full principal at maturity (bullet loan)
  * `BalloonLoan` — level payments amortizing down to a final lump-sum `balloon_amount`

### 4. Derivatives Pricing (`finance_math.derivatives`)
Implements no-arbitrage forward pricing and option valuation using standard-library `math.erf` for $N(x)$:

* **`ForwardContract`:** Continuous-compounding theoretical forward price $F_0 = S_0 e^{(r - q)T}$ and mark-to-market `.contract_value()` for long or short positions.
* **`OptionSpec` & `OptionType` (`CALL`, `PUT`):** Validated immutable contract specification supporting continuous dividend yield $q$.
* **`BlackScholesPricer`:** Closed-form European option pricing (with $T = 0$ and $\sigma = 0$ limits), full analytical Greeks (`delta`, `gamma`, `theta`, `vega`, `rho`), and bisection-based `.implied_volatility()`.
* **`BinomialTreePricer`:** Vectorized Cox–Ross–Rubinstein (CRR) tree for both European and American options, with a built-in check ensuring risk-neutral probability $p \in [0, 1]$.

---

## Quick Start Examples

### Interest Rates & Real Yield

```python
from datetime import date
from finance_math.rates import (
    CommercialDiscount,
    CompoundInterest,
    DayCountConvention,
    RateConverter,
)

# 1. Price a Treasury bill using exact ACT/365 day count
t = DayCountConvention.ACT_365.year_fraction(date(2026, 1, 15), date(2026, 7, 15))
tbill = CommercialDiscount(discount_rate=0.052)
price = tbill.present_value(future_amount=10_000.0, years=t)
simple_equiv = RateConverter.discount_to_simple_interest(0.052, t)

# 2. Effective annual rate & inflation-adjusted real yield
monthly = CompoundInterest(nominal_rate=0.06, compounding_per_year=12)
ear = monthly.effective_annual_rate()
real = RateConverter.real_rate(nominal_rate=ear, inflation_rate=0.035)
```

### Cash Flows, Annuities & XIRR

```python
from datetime import date
from finance_math.cashflows import (
    DatedCashFlowStream,
    GrowingAnnuity,
    PaymentTiming,
)

# Growing annuity (finite, paid at end of each period)
annuity = GrowingAnnuity(first_payment=1_000.0, growth_rate=0.06, n_periods=5, timing=PaymentTiming.ORDINARY)
pv = annuity.present_value(periodic_rate=0.12)  # ~4,010.91

# Irregularly dated XIRR (works cleanly even for zero/negative rates)
stream = DatedCashFlowStream(
    dates=(date(2026, 1, 1), date(2026, 4, 1), date(2026, 10, 1), date(2026, 12, 31)),
    amounts=(-10_000.0, 2_000.0, 3_500.0, 6_000.0),
)
xirr = stream.xirr()
```

### Comparing Loan Repayment Schedules

```python
from finance_math.loans import AnnuityLoan, EqualPrincipalLoan, LoanSpec

spec = LoanSpec(principal=500_000.0, annual_rate=0.075, term_periods=300, payments_per_year=12)

for loan in (AnnuityLoan(spec), EqualPrincipalLoan(spec)):
    print(
        f"{loan.__class__.__name__}: "
        f"First PMT = {loan.first_installment():,.2f} | "
        f"Total Interest = {loan.total_interest():,.2f} | "
        f"EAR = {loan.effective_annual_rate():.2%}"
    )

# Export full period-by-period schedule as a Pandas DataFrame
df_schedule = AnnuityLoan(spec).schedule()
```

### Options Pricing, Greeks & Implied Volatility

```python
from finance_math.derivatives import (
    BinomialTreePricer,
    BlackScholesPricer,
    OptionSpec,
    OptionType,
)

spec = OptionSpec(
    spot=100.0,
    strike=90.0,
    time_to_maturity=0.5,
    risk_free_rate=0.06,
    volatility=0.35,
    option_type=OptionType.CALL,
    dividend_yield=0.02,
)

bs = BlackScholesPricer()
price = bs.price(spec)       # ~16.1531
greeks = bs.greeks(spec)     # delta, gamma, theta, vega, rho
iv = bs.implied_volatility(spec, market_price=price)

# Compare against an American put priced via CRR binomial tree
am_put_spec = OptionSpec(100.0, 105.0, 1.0, 0.05, 0.25, OptionType.PUT)
am_put_price = BinomialTreePricer(steps=200, american=True).price(am_put_spec)
```

---

## Running Tests

Run the full `pytest` suite from the repository root:

```bash
pytest -v
```

To run tests for an individual module:

```bash
pytest -v tests/test_rates.py
pytest -v tests/test_cashflows.py
pytest -v tests/test_loans.py
pytest -v tests/test_derivatives.py
```
