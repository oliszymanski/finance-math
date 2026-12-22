from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

import numpy as np


class DerivativeValidationError(ValueError):
    """Raised when option, forward, volatility, or maturity parameters are invalid."""


class OptionType(Enum):
    """Option payoff direction."""

    CALL = "call"
    PUT = "put"


def _norm_pdf(x: float) -> float:
    """Standard normal probability density function phi(x)."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function N(x) via math.erf."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# ---------------------------------------------------------------------------
# Forward Contracts (Podgórska Ch. 9.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForwardContract:
    """Continuous-compounding forward contract on an asset with yield q."""

    spot: float
    time_to_maturity: float
    risk_free_rate: float
    dividend_yield: float = 0.0

    def __post_init__(self) -> None:
        if self.spot <= 0:
            raise DerivativeValidationError("spot must be positive.")
        if self.time_to_maturity < 0:
            raise DerivativeValidationError("time_to_maturity cannot be negative.")

    def theoretical_price(self) -> float:
        """No-arbitrage forward price: F_0 = S_0 * exp((r - q) * T)."""
        return self.spot * math.exp(
            (self.risk_free_rate - self.dividend_yield) * self.time_to_maturity
        )

    def contract_value(self, delivery_price: float, is_long: bool = True) -> float:
        """Present value of a forward contract struck at delivery_price."""
        pv_diff = self.spot * math.exp(
            -self.dividend_yield * self.time_to_maturity
        ) - delivery_price * math.exp(-self.risk_free_rate * self.time_to_maturity)
        return pv_diff if is_long else -pv_diff


# ---------------------------------------------------------------------------
# Options Specifications & Polymorphic Pricers (Podgórska Ch. 9.3–9.5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OptionSpec:
    """Validated, immutable specification for a vanilla equity/FX option."""

    spot: float
    strike: float
    time_to_maturity: float
    risk_free_rate: float
    volatility: float
    option_type: OptionType = OptionType.CALL
    dividend_yield: float = 0.0

    def __post_init__(self) -> None:
        if self.spot <= 0:
            raise DerivativeValidationError("spot must be positive.")
        if self.strike <= 0:
            raise DerivativeValidationError("strike must be positive.")
        if self.time_to_maturity < 0:
            raise DerivativeValidationError("time_to_maturity cannot be negative.")
        if self.volatility < 0:
            raise DerivativeValidationError("volatility cannot be negative.")


class BaseOptionPricer(ABC):
    """Abstract contract for option valuation models."""

    @abstractmethod
    def price(self, spec: OptionSpec) -> float:
        """Return theoretical option price."""


class BlackScholesPricer(BaseOptionPricer):
    """Black–Scholes–Merton European option pricer, Greeks, and implied volatility."""

    def _d1_d2(self, spec: OptionSpec) -> tuple[float, float]:
        if spec.time_to_maturity == 0 or spec.volatility == 0:
            raise DerivativeValidationError(
                "d1/d2 require time_to_maturity > 0 and volatility > 0."
            )
        sqrt_t = math.sqrt(spec.time_to_maturity)
        d1 = (
            math.log(spec.spot / spec.strike)
            + (spec.risk_free_rate - spec.dividend_yield + 0.5 * spec.volatility**2)
            * spec.time_to_maturity
        ) / (spec.volatility * sqrt_t)
        d2 = d1 - spec.volatility * sqrt_t
        return d1, d2

    def price(self, spec: OptionSpec) -> float:
        """European Call/Put price (handles T == 0 and sigma == 0 limits)."""
        if spec.time_to_maturity == 0:
            if spec.option_type is OptionType.CALL:
                return max(spec.spot - spec.strike, 0.0)
            return max(spec.strike - spec.spot, 0.0)

        if spec.volatility == 0:
            fwd_pv = spec.spot * math.exp(-spec.dividend_yield * spec.time_to_maturity)
            strike_pv = spec.strike * math.exp(-spec.risk_free_rate * spec.time_to_maturity)
            if spec.option_type is OptionType.CALL:
                return max(fwd_pv - strike_pv, 0.0)
            return max(strike_pv - fwd_pv, 0.0)

        d1, d2 = self._d1_d2(spec)
        disc_q = math.exp(-spec.dividend_yield * spec.time_to_maturity)
        disc_r = math.exp(-spec.risk_free_rate * spec.time_to_maturity)

        if spec.option_type is OptionType.CALL:
            return spec.spot * disc_q * _norm_cdf(d1) - spec.strike * disc_r * _norm_cdf(d2)
        return spec.strike * disc_r * _norm_cdf(-d2) - spec.spot * disc_q * _norm_cdf(-d1)

    def greeks(self, spec: OptionSpec) -> dict[str, float]:
        """Return Delta, Gamma, Theta (per year), Vega (per 1.0 vol), and Rho (per 1.0 rate)."""
        d1, d2 = self._d1_d2(spec)
        sqrt_t = math.sqrt(spec.time_to_maturity)
        disc_q = math.exp(-spec.dividend_yield * spec.time_to_maturity)
        disc_r = math.exp(-spec.risk_free_rate * spec.time_to_maturity)
        pdf_d1 = _norm_pdf(d1)

        gamma = (disc_q * pdf_d1) / (spec.spot * spec.volatility * sqrt_t)
        vega = spec.spot * disc_q * pdf_d1 * sqrt_t
        common_theta = -(spec.spot * disc_q * pdf_d1 * spec.volatility) / (2.0 * sqrt_t)

        if spec.option_type is OptionType.CALL:
            delta = disc_q * _norm_cdf(d1)
            theta = (
                common_theta
                - spec.risk_free_rate * spec.strike * disc_r * _norm_cdf(d2)
                + spec.dividend_yield * spec.spot * disc_q * _norm_cdf(d1)
            )
            rho = spec.strike * spec.time_to_maturity * disc_r * _norm_cdf(d2)
        else:
            delta = disc_q * (_norm_cdf(d1) - 1.0)
            theta = (
                common_theta
                + spec.risk_free_rate * spec.strike * disc_r * _norm_cdf(-d2)
                - spec.dividend_yield * spec.spot * disc_q * _norm_cdf(-d1)
            )
            rho = -spec.strike * spec.time_to_maturity * disc_r * _norm_cdf(-d2)

        return {
            "delta": delta,
            "gamma": gamma,
            "theta": theta,
            "vega": vega,
            "rho": rho,
        }

    def implied_volatility(
        self,
        spec: OptionSpec,
        market_price: float,
        low: float = 1e-6,
        high: float = 5.0,
        tol: float = 1e-8,
        max_iter: int = 100,
    ) -> float:
        """Solve for Black–Scholes implied volatility via bracketed bisection."""
        if market_price < 0:
            raise DerivativeValidationError("market_price cannot be negative.")
        if spec.time_to_maturity <= 0:
            raise DerivativeValidationError("implied_volatility requires time_to_maturity > 0.")

        def f(sigma: float) -> float:
            candidate = OptionSpec(
                spot=spec.spot,
                strike=spec.strike,
                time_to_maturity=spec.time_to_maturity,
                risk_free_rate=spec.risk_free_rate,
                volatility=sigma,
                option_type=spec.option_type,
                dividend_yield=spec.dividend_yield,
            )
            return self.price(candidate) - market_price

        f_low = f(low)
        f_high = f(high)
        if f_low * f_high > 0:
            raise DerivativeValidationError(
                f"Implied volatility not bracketed in [{low}, {high}] for market_price={market_price}."
            )

        for _ in range(max_iter):
            mid = 0.5 * (low + high)
            f_mid = f(mid)
            if abs(f_mid) < tol or abs(high - low) < tol:
                return mid
            if f_low * f_mid < 0:
                high, f_high = mid, f_mid
            else:
                low, f_low = mid, f_mid

        raise DerivativeValidationError(
            f"Implied volatility solver did not converge within {max_iter} iterations."
        )


class BinomialTreePricer(BaseOptionPricer):
    """Cox–Ross–Rubinstein (CRR) binomial tree supporting European and American options."""

    def __init__(self, steps: int = 100, american: bool = False) -> None:
        if steps <= 0:
            raise DerivativeValidationError("steps must be a positive integer.")
        self.steps = steps
        self.american = american

    def price(self, spec: OptionSpec) -> float:
        if spec.time_to_maturity == 0:
            if spec.option_type is OptionType.CALL:
                return max(spec.spot - spec.strike, 0.0)
            return max(spec.strike - spec.spot, 0.0)

        dt = spec.time_to_maturity / self.steps
        u = math.exp(spec.volatility * math.sqrt(dt))
        d = 1.0 / u
        growth = math.exp((spec.risk_free_rate - spec.dividend_yield) * dt)
        p = (growth - d) / (u - d)

        if not (0.0 <= p <= 1.0):
            raise DerivativeValidationError(
                f"Risk-neutral probability p={p:.4f} is outside [0, 1]; increase steps."
            )

        disc = math.exp(-spec.risk_free_rate * dt)
        j = np.arange(self.steps + 1)
        terminal_prices = spec.spot * (u**j) * (d ** (self.steps - j))

        if spec.option_type is OptionType.CALL:
            values = np.maximum(terminal_prices - spec.strike, 0.0)
        else:
            values = np.maximum(spec.strike - terminal_prices, 0.0)

        for step in range(self.steps - 1, -1, -1):
            values = disc * (p * values[1:] + (1.0 - p) * values[:-1])
            if self.american:
                k = np.arange(step + 1)
                spot_t = spec.spot * (u**k) * (d ** (step - k))
                if spec.option_type is OptionType.CALL:
                    intrinsic = np.maximum(spot_t - spec.strike, 0.0)
                else:
                    intrinsic = np.maximum(spec.strike - spot_t, 0.0)
                values = np.maximum(values, intrinsic)

        return float(values[0])
