#===============================================================================
#   IMPORTS
#===============================================================================

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from enum import Enum

import numpy as np



#===============================================================================
#   FUNCTIONS AND CLASSES
#===============================================================================

class RateValidationError(ValueError):
    """Raised when interest rate, discount rate, or time parameters are invalid."""



class DayCountConvention(Enum):
    """standard day-count convention for year-fraction calculation"""

    ACT_365 = "ACT/365"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"

    def year_fraction(self, start_date : date, end_date : date) -> float:
        if ( end_date < start_date ): raise RateValidationError("end_date cannot precede start_date.")
        if (self is DayCountConvention.ACT_365): return (end_date - start_date).days / 365
        if (self is DayCountConvention.ACT_360): return (end_date - start_date).days / 360

        d1 = min(start_date.day, 30)
        d2 = min(end_date.day, 30)

        days_360 = (
            360 * (end_date.year - start_date.year)
            + 30 * (end_date.month - start_date.month)
            + (d1 - d2)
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
    def accumulation_factor(self, years : float | np.ndarray) -> float | np.ndarray:
        """Growth factor A(t) = FV / PV for horizon t in years."""



    def discount_factor(self, years : float | np.ndarray) -> float | np.ndarray:
        """Present value factor v(t) = 1 / A(t)."""
        return 1.0 / self.accumulation_factor(years)



    def future_value(self, principal : float, years : float | np.ndarray) -> float | np.ndarray:
        self._validate_principal(principal)
        return principal * self.accumulation_factor(years)



    def present_value(self, future_amount : float, years : float | np.ndarray) -> float | np.ndarray:
        self._validate_principal(future_amount)
        return future_amount * self.discount_factor(years)



    def interest_earned(self, principal: float, years: float | np.ndarray) -> float | np.ndarray:
        return self.future_value(principal, years) - principal



    @abstractmethod
    def effective_annual_rate(self) -> None:
        """Simple interest model: FV = PV * (1 + r * t) (Podgórska Ch. 1)."""
        annual_rate : float


    @staticmethod
    def _validate_principal(amount : float) -> None:
        if (amount < 0): raise RateValidationError("Principal or future amount cannot be negative.")
