# ===============================================================================
#   IMPORTS
# ===============================================================================

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from enum import Enum

from typing import cast

import numpy as np

# ===============================================================================
#   FUNCTIONS AND CLASSES
# ===============================================================================


class RateValidationError(ValueError):
    """Raised when interest rate, discount rate, or time parameters are invalid."""


class DayCountConvention(Enum):
    """standard day-count convention for year-fraction calculation"""

    ACT_365 = "ACT/365"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"

    def year_fraction(self, start_date: date, end_date: date) -> float:
        if end_date < start_date:
            raise RateValidationError("end_date cannot precede start_date.")
        if self is DayCountConvention.ACT_365:
            return (end_date - start_date).days / 365
        if self is DayCountConvention.ACT_360:
            return (end_date - start_date).days / 360

        d1 = min(start_date.day, 30)
        d2 = min(end_date.day, 30)

        days_360 = (
            360 * (end_date.year - start_date.year)
            + 30 * (end_date.month - start_date.month)
            + (d2 - d1)
        )

        return days_360 / 360.0


class InterestRegime(ABC):
    """
    Polymorphic contract for all interest and discounting regimes.

    Basically its a set of rules and conditions, which determine how interest rates
    should be set in an economy.

    those rules are:
        1. accumulation factor -
        2. discount factor -
        3. future value -
    """

    @abstractmethod
    def accumulation_factor(self, years: float | np.ndarray) -> float | np.ndarray:
        """Growth factor A(t) = FV / PV for horizon t in years."""

    def discount_factor(self, years: float | np.ndarray) -> float | np.ndarray:
        """Present value factor v(t) = 1 / A(t)."""
        return 1.0 / self.accumulation_factor(years)

    def future_value(self, principal: float, years: float | np.ndarray) -> float | np.ndarray:
        self._validate_principal(principal)
        return principal * self.accumulation_factor(years)

    def present_value(self, future_amount: float, years: float | np.ndarray) -> float | np.ndarray:
        self._validate_principal(future_amount)
        return future_amount * self.discount_factor(years)

    def interest_earned(self, principal: float, years: float | np.ndarray) -> float | np.ndarray:
        return self.future_value(principal, years) - principal

    @abstractmethod
    def effective_annual_rate(self) -> float:
        """Equivalent 1-year effective rate."""

    @staticmethod
    def _validate_principal(amount: float) -> None:
        if amount < 0:
            raise RateValidationError("Principal or future amount cannot be negative.")


@dataclass(frozen=True)
class CommercialDiscount(InterestRegime):
    """Simple commercial discount model: PV = FV * (1 - d * t) (Podgórska Ch. 2)."""

    discount_rate: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.discount_rate < 1.0):
            raise RateValidationError("Commercial discount_rate must be in [0, 1).")

    def accumulation_factor(self, years: float | np.ndarray) -> float | np.ndarray:
        denom = 1.0 - self.discount_rate * years
        if np.any(denom <= 0):
            raise RateValidationError("d * t must be strictly less than 1.")

        return 1.0 / denom

    def effective_annual_rate(self) -> float:
        return self.discount_rate / (1.0 - self.discount_rate)


@dataclass(frozen=True)
class ContinuousInterest(InterestRegime):
    """
    Definition: an interest rate, which is always added to a given balance constantly.
    """

    continuous_rate: float

    def accumulation_factor(self, years: float | np.ndarray) -> float | np.ndarray:
        return np.exp(self.continuous_rate * years)

    def effective_annual_rate(self) -> float:
        return float(np.exp(self.continuous_rate) - 1.0)


class RateConverter:
    """
    Basic Rate converter. Rates used here:
        - simple interest
        - nominal interest
        - effective interest
        - continuous interest

    Stateless conversion and averaging utilities
    """

    @staticmethod
    def discount_to_simple_interest(discount_rate: float, years: float) -> float:
        denom = 1.0 - discount_rate * years

        if denom <= 0:
            raise RateValidationError("d * t must be strictly less than 1.")
        return discount_rate / denom

    @staticmethod
    def simple_interest_to_discount(simple_rate: float, years: float) -> float:
        """d = r / (1 + r * t)."""
        denom = 1.0 + simple_rate * years
        if denom <= 0:
            raise RateValidationError("1 + r * t must be positive.")

        return simple_rate / denom

    @staticmethod
    def nominal_to_effective(nominal_rate: float, compounding_per_year: int) -> float:
        if compounding_per_year <= 0:
            raise RateValidationError("compounding_per_year must be a positive integer.")
        return (1.0 + nominal_rate / compounding_per_year) ** compounding_per_year - 1.0

    @staticmethod
    def effective_to_nominal(effective_rate: float, compounding_per_year: int) -> float:
        if effective_rate <= -1.0:
            raise RateValidationError("Effective rate must exceed -100% (-1.0).")
        if compounding_per_year <= 0:
            raise RateValidationError("compounding_per_year must be a positive integer.")
        return float(
            compounding_per_year * ((1.0 + effective_rate) ** (1.0 / compounding_per_year) - 1.0)
        )

    @staticmethod
    def effective_to_continuous(effective_rate: float) -> float:
        if effective_rate <= -1.0:
            raise RateValidationError("Effective rate must exceed -100% (-1.0).")
        return float(np.log(1.0 + effective_rate))

    @staticmethod
    def continuous_to_effective(continuous_rate: float) -> float:
        """r_eff = exp(r_c) - 1."""
        return float(np.exp(continuous_rate) - 1.0)

    @staticmethod
    def real_rate(
        nominal_rate: float | np.ndarray, inflation_rate: float | np.ndarray
    ) -> float | np.ndarray:
        """Exact Fisher equation r_real = (r_nom - pi) / (1 + pi)."""
        if np.any(np.asarray(inflation_rate) <= -1.0):
            raise RateValidationError("inflation_rate must exceed -100%.")
        return (nominal_rate - inflation_rate) / (1.0 + inflation_rate)

    @staticmethod
    def average_simple_rate(
        rates: np.ndarray | list[float], durations: np.ndarray | list[float]
    ) -> float:
        """Time-weighted arithmetic mean rate."""

        r = np.asarray(rates, dtype=float)
        t = np.asarray(durations, dtype=float)
        if r.shape != t.shape or np.sum(t) <= 0:
            raise RateValidationError(
                "rates and durations must match in shape with positive total duration."
            )
        return float(np.sum(r * t) / np.sum(t))

    @staticmethod
    def average_compound_rate(
        rates: np.ndarray | list[float], periods: np.ndarray | list[float]
    ) -> float:
        """Time-weighted geometric mean rate."""

        r = np.asarray(rates, dtype=float)
        n = np.asarray(periods, dtype=float)
        if r.shape != n.shape or np.sum(n) <= 0:
            raise RateValidationError(
                "rates and periods must match in shape with positive total periods."
            )
        if np.any(r <= -1.0):
            raise RateValidationError("All period rates must exceed -100%.")
        total_growth = np.prod((1.0 + r) ** n)
        return float(total_growth ** (1.0 / np.sum(n)) - 1.0)


@dataclass(frozen=True)
class SimpleInterest(InterestRegime):
    """
    Simple interest model: FV = PV * (1 + r * t)
    """

    annual_rate: float

    def __post_init__(self) -> None:
        if self.annual_rate <= -1.0:
            raise RateValidationError(
                "Simple annual_rate must be greater than -100% (more than -1.0)."
            )

    def accumulation_factor(self, years: float | np.ndarray) -> float | np.ndarray:
        return 1.0 + self.annual_rate * years

    def effective_annual_rate(self) -> float:
        return self.annual_rate


@dataclass(frozen=True)
class CompoundInterest(InterestRegime):
    """
    Periodic or mixed sub-period compound interest
    """

    nominal_rate: float
    compounding_per_year: int = 1
    simple_for_fractional_period: bool = False

    def __post_init__(self) -> None:
        if self.compounding_per_year <= 0:
            raise RateValidationError("compounding_per_year must be a positive integer.")
        if self.nominal_rate <= -self.compounding_per_year:
            raise RateValidationError("Periodic rate must exceed -100% (or 1.0)")

    def accumulation_factor(self, years: float | np.ndarray) -> float | np.ndarray:
        m = self.compounding_per_year
        r_m = self.nominal_rate / m
        total_periods = m * years

        if not (self.simple_for_fractional_period):
            return (1.0 + r_m) ** total_periods

        full_periods = np.floor(total_periods)
        frac_period = total_periods - full_periods

        return ((1.0 + r_m) ** full_periods) * (1.0 + r_m * frac_period)

    def effective_annual_rate(self) -> float:
        m = self.compounding_per_year
        return (1.0 + self.nominal_rate / m) ** m - 1.0
