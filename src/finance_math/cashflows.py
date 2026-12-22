# ===============================================================================
#   IMPORTS
# ===============================================================================

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum

import numpy as np
import pandas as pd

from finance_math.rates import DayCountConvention, InterestRegime



# ===============================================================================
#   CLASSES AND FUNCTIONS
# ===============================================================================

class CashFlowValidationError(ValueError):
    """Raised when cash flow schedules, dates, rates, or growth inputs are invalid."""


class PaymentTiming(Enum):
    """Annuity payment timing convention (Podgórska Ch. 5.1)."""

    ORDINARY = "ordinary"  # Paid at end of period (z dołu)
    DUE = "due"  # Paid at beginning of period (z góry)


@dataclass(frozen=True)
class CashFlowStream:
    """Evenly or explicitly period-indexed cash flows (Ch. 4 & Ch. 7)."""

    amounts: tuple[float, ...]
    periods: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.amounts) == 0:
            raise CashFlowValidationError("amounts cannot be empty.")
        if self.periods is not None:
            if len(self.periods) != len(self.amounts):
                raise CashFlowValidationError("periods and amounts must have the same length.")
            if any(t < 0 for t in self.periods):
                raise CashFlowValidationError("periods cannot be negative.")

    @classmethod
    def from_sequences(
        cls,
        amounts: Sequence[float] | np.ndarray,
        periods: Sequence[float] | np.ndarray | None = None,
    ) -> CashFlowStream:
        amt_tuple = tuple(float(x) for x in amounts)
        per_tuple = None if periods is None else tuple(float(t) for t in periods)
        return cls(amounts=amt_tuple, periods=per_tuple)

    @property
    def _t(self) -> np.ndarray:
        if self.periods is not None:
            return np.asarray(self.periods, dtype=float)
        return np.arange(len(self.amounts), dtype=float)

    @property
    def _cf(self) -> np.ndarray:
        return np.asarray(self.amounts, dtype=float)

    def present_value(self, regime: InterestRegime, years_per_period: float = 1.0) -> float:
        """Discount every cash flow back to t = 0 using any InterestRegime from rates.py."""
        if years_per_period <= 0:
            raise CashFlowValidationError("years_per_period must be positive.")
        times_in_years = self._t * years_per_period
        discount_factors = np.asarray(regime.discount_factor(times_in_years), dtype=float)
        return float(np.sum(self._cf * discount_factors))

    def future_value(
        self,
        regime: InterestRegime,
        horizon_period: float | None = None,
        years_per_period: float = 1.0,
    ) -> float:
        """Compound every cash flow forward to horizon_period (defaults to max period)."""
        if years_per_period <= 0:
            raise CashFlowValidationError("years_per_period must be positive.")
        t = self._t
        target = float(np.max(t)) if horizon_period is None else horizon_period
        deltas_years = (target - t) * years_per_period
        if np.any(deltas_years < 0):
            raise CashFlowValidationError("horizon_period must be >= all cash flow periods.")
        acc_factors = np.asarray(regime.accumulation_factor(deltas_years), dtype=float)
        return float(np.sum(self._cf * acc_factors))

    def npv(self, periodic_rate: float) -> float:
        """Net Present Value at a constant periodic discount rate r."""
        if periodic_rate <= -1.0:
            raise CashFlowValidationError("periodic_rate must exceed -100% (-1.0).")
        t = self._t
        return float(np.sum(self._cf / ((1.0 + periodic_rate) ** t)))

    def irr(
        self,
        low: float = -0.9999,
        high: float = 10.0,
        tol: float = 1e-10,
        max_iter: int = 200,
    ) -> float:
        """Periodic Internal Rate of Return via bracketed bisection (handles uneven periods)."""
        cf = self._cf
        if not (np.any(cf > 0) and np.any(cf < 0)):
            raise CashFlowValidationError(
                "IRR requires at least one positive and one negative cash flow."
            )
        return _bisect_root(lambda r: self.npv(r), low=low, high=high, tol=tol, max_iter=max_iter)

    def macaulay_duration(self, periodic_rate: float) -> float:
        """Macaulay Duration in periods (Podgórska Ch. 7.4)."""
        pv = self.npv(periodic_rate)
        if np.isclose(pv, 0.0):
            raise CashFlowValidationError("Cannot compute duration when PV is zero.")
        t = self._t
        pv_weights = (self._cf / ((1.0 + periodic_rate) ** t)) / pv
        return float(np.sum(t * pv_weights))

    def modified_duration(self, periodic_rate: float) -> float:
        """Modified Duration: D_mac / (1 + r)."""
        return self.macaulay_duration(periodic_rate) / (1.0 + periodic_rate)

    def payback_period(self) -> float | None:
        """Simple (undiscounted) payback period with linear interpolation; None if never recovered."""
        t = self._t
        cum = np.cumsum(self._cf)
        positive_idx = np.where(cum >= 0.0)[0]
        if len(positive_idx) == 0:
            return None
        first_pos = int(positive_idx[0])
        if first_pos == 0:
            return float(t[0])
        prev_cum = cum[first_pos - 1]
        cf_curr = self._cf[first_pos]
        if cf_curr <= 0:
            return float(t[first_pos])
        frac = -prev_cum / cf_curr
        return float(t[first_pos - 1] + frac * (t[first_pos] - t[first_pos - 1]))

    def to_dataframe(
        self, regime: InterestRegime | None = None, years_per_period: float = 1.0
    ) -> pd.DataFrame:
        """Export cash flow schedule as a Pandas DataFrame for Plotly/Streamlit."""
        t = self._t
        cf = self._cf
        data: dict[str, np.ndarray] = {
            "period": t,
            "cash_flow": cf,
            "cumulative_cash_flow": np.cumsum(cf),
        }
        if regime is not None:
            df_factors = np.asarray(regime.discount_factor(t * years_per_period), dtype=float)
            pvs = cf * df_factors
            data["discount_factor"] = df_factors
            data["present_value"] = pvs
            data["cumulative_pv"] = np.cumsum(pvs)
        return pd.DataFrame(data)


@dataclass(frozen=True)
class DatedCashFlowStream:
    """Irregularly dated cash flows supporting XNPV and XIRR (safe for r <= 0)."""

    dates: tuple[date, ...]
    amounts: tuple[float, ...]
    day_count: DayCountConvention = DayCountConvention.ACT_365

    def __post_init__(self) -> None:
        if len(self.dates) == 0 or len(self.dates) != len(self.amounts):
            raise CashFlowValidationError("dates and amounts must be non-empty and equal length.")

    def _sorted_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        pairs = sorted(zip(self.dates, self.amounts, strict=True), key=lambda p: p[0])
        start_date = pairs[0][0]
        year_fracs = np.array(
            [self.day_count.year_fraction(start_date, d) for d, _ in pairs],
            dtype=float,
        )
        amts = np.array([float(a) for _, a in pairs], dtype=float)
        return year_fracs, amts

    def xnpv(self, annual_rate: float) -> float:
        """Exact XNPV supporting zero and negative discount rates (unlike Excel's XNPV)."""
        if annual_rate <= -1.0:
            raise CashFlowValidationError("annual_rate must exceed -100% (-1.0).")
        t, cf = self._sorted_arrays()
        return float(np.sum(cf / ((1.0 + annual_rate) ** t)))

    def xirr(
        self,
        low: float = -0.9999,
        high: float = 10.0,
        tol: float = 1e-10,
        max_iter: int = 200,
    ) -> float:
        """Annualized Internal Rate of Return (XIRR) via bracketed bisection."""
        _, cf = self._sorted_arrays()
        if not (np.any(cf > 0) and np.any(cf < 0)):
            raise CashFlowValidationError(
                "XIRR requires at least one positive and one negative cash flow."
            )
        return _bisect_root(lambda r: self.xnpv(r), low=low, high=high, tol=tol, max_iter=max_iter)


class BaseAnnuity(ABC):
    """Abstract contract for constant, growing, and perpetual annuities."""

    @abstractmethod
    def present_value(self, periodic_rate: float) -> float:
        """Value of the annuity at t = 0."""

    def future_value(self, periodic_rate: float, n_periods: int) -> float:
        """Accumulated value at t = n_periods."""
        if periodic_rate <= -1.0:
            raise CashFlowValidationError("periodic_rate must exceed -100% (-1.0).")
        if n_periods < 0:
            raise CashFlowValidationError("n_periods cannot be negative.")
        return self.present_value(periodic_rate) * ((1.0 + periodic_rate) ** n_periods)


@dataclass(frozen=True)
class LevelAnnuity(BaseAnnuity):
    """Finite constant-payment annuity (Renta o stałych ratach — Podgórska Ch. 5.2)."""

    payment: float
    n_periods: int
    timing: PaymentTiming = PaymentTiming.ORDINARY

    def __post_init__(self) -> None:
        if self.n_periods <= 0:
            raise CashFlowValidationError("n_periods must be a positive integer.")

    def present_value(self, periodic_rate: float) -> float:
        if periodic_rate <= -1.0:
            raise CashFlowValidationError("periodic_rate must exceed -100% (-1.0).")
        if np.isclose(periodic_rate, 0.0):
            pv = self.payment * self.n_periods
        else:
            pv = self.payment * (1.0 - (1.0 + periodic_rate) ** (-self.n_periods)) / periodic_rate
        if self.timing is PaymentTiming.DUE:
            pv *= 1.0 + periodic_rate
        return float(pv)

    def to_cash_flow_stream(self) -> CashFlowStream:
        """Convert into a CashFlowStream for use with any InterestRegime, duration, or DataFrame."""
        start = 0 if self.timing is PaymentTiming.DUE else 1
        periods = tuple(float(p) for p in range(start, start + self.n_periods))
        amounts = tuple(float(self.payment) for _ in range(self.n_periods))
        return CashFlowStream(amounts=amounts, periods=periods)


@dataclass(frozen=True)
class GrowingAnnuity(BaseAnnuity):
    """Finite annuity whose payments grow at rate g per period (Podgórska Ch. 5.4)."""

    first_payment: float
    growth_rate: float
    n_periods: int
    timing: PaymentTiming = PaymentTiming.ORDINARY

    def __post_init__(self) -> None:
        if self.n_periods <= 0:
            raise CashFlowValidationError("n_periods must be a positive integer.")
        if self.growth_rate <= -1.0:
            raise CashFlowValidationError("growth_rate must exceed -100% (-1.0).")

    def present_value(self, periodic_rate: float) -> float:
        if periodic_rate <= -1.0:
            raise CashFlowValidationError("periodic_rate must exceed -100% (-1.0).")
        if np.isclose(periodic_rate, self.growth_rate):
            # L'Hôpital limit when r == g: PV = n * C1 / (1 + r)
            pv = self.first_payment * self.n_periods / (1.0 + periodic_rate)
        else:
            ratio = (1.0 + self.growth_rate) / (1.0 + periodic_rate)
            pv = (
                self.first_payment
                * (1.0 - ratio**self.n_periods)
                / (periodic_rate - self.growth_rate)
            )
        if self.timing is PaymentTiming.DUE:
            pv *= 1.0 + periodic_rate
        return float(pv)

    def to_cash_flow_stream(self) -> CashFlowStream:
        start = 0 if self.timing is PaymentTiming.DUE else 1
        periods = tuple(float(p) for p in range(start, start + self.n_periods))
        amounts = tuple(
            float(self.first_payment * ((1.0 + self.growth_rate) ** k))
            for k in range(self.n_periods)
        )
        return CashFlowStream(amounts=amounts, periods=periods)


@dataclass(frozen=True)
class Perpetuity(BaseAnnuity):
    """Infinite constant or growing cash flow stream (Gordon model when g > 0)."""

    first_payment: float
    growth_rate: float = 0.0
    timing: PaymentTiming = PaymentTiming.ORDINARY

    def present_value(self, periodic_rate: float) -> float:
        if periodic_rate <= self.growth_rate:
            raise CashFlowValidationError(
                "Perpetuity requires periodic_rate > growth_rate for convergence."
            )
        pv = self.first_payment / (periodic_rate - self.growth_rate)
        if self.timing is PaymentTiming.DUE:
            pv *= 1.0 + periodic_rate
        return float(pv)


def _bisect_root(
    func: Callable[[float], float],
    low: float,
    high: float,
    tol: float,
    max_iter: int,
) -> float:
    f_low = func(low)
    f_high = func(high)
    if np.isclose(f_low, 0.0, atol=tol):
        return low
    if np.isclose(f_high, 0.0, atol=tol):
        return high
    if f_low * f_high > 0:
        raise CashFlowValidationError(
            f"Root not bracketed in [{low}, {high}]. Cash flows may have no real IRR "
            "or multiple sign changes requiring a narrower search interval."
        )

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        f_mid = func(mid)
        if abs(f_mid) < tol or abs(high - low) < tol:
            return mid
        if f_low * f_mid < 0:
            high, f_high = mid, f_mid
        else:
            low, f_low = mid, f_mid

    raise CashFlowValidationError(f"IRR solver did not converge within {max_iter} iterations.")
