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