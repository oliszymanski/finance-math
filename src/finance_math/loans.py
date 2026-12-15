#======================================================================================
#   IMPORTS
#======================================================================================

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np
import pandas as pd



#======================================================================================
#   CLASSES AND FUNCTIONS
#======================================================================================

class FinanceMathError(ValueError):
    """Base exception for invalid financial parameters."""


@dataclass(frozen=True)
class LoanSpec:
    """Validated, immutable specification of a fixed-rate installment loan."""
    principal: float
    annual_rate: float
    term_months: int
    payments_per_year: int = 12

    def __post_init__(self) -> None:
        if self.principal <= 0:
            raise FinanceMathError("Principal must be positive.")
        if self.annual_rate < 0:
            raise FinanceMathError("Annual interest rate cannot be negative.")
        if self.term_months <= 0:
            raise FinanceMathError("Loan term must be at least 1 period.")
        if self.payments_per_year <= 0:
            raise FinanceMathError("Payments per year must be positive.")

    @property
    def periodic_rate(self) -> float:
        return self.annual_rate / self.payments_per_year


class BaseLoan(ABC):
    """Abstract base class defining a uniform contract for all repayment schedules."""

    def __init__(self, spec: LoanSpec) -> None:
        self.spec = spec

    @abstractmethod
    def schedule(self) -> pd.DataFrame:
        """Returns period-by-period amortization table."""

    def total_interest(self) -> float:
        df = self.schedule()
        return round(float(df["interest"].sum()), 2)

    def total_payment(self) -> float:
        df = self.schedule()
        return round(float(df["installment"].sum()), 2)

    def first_installment(self) -> float:
        return round(float(self.schedule().loc[0, "installment"]), 2)


class AnnuityLoan(BaseLoan):
    """Equal total installments (Rata annuitetowa / stała — Podgórska Ch. 6.3)."""

    def schedule(self) -> pd.DataFrame:
        n = self.spec.term_months
        r = self.spec.periodic_rate
        p0 = self.spec.principal

        periods = np.arange(1, n + 1)
        if r == 0:
            installment = np.full(n, p0 / n)
        else:
            factor = (1.0 + r) ** n
            pmt = p0 * (r * factor) / (factor - 1.0)
            installment = np.full(n, pmt)

        # Vectorized remaining balance at start of each period t: B_{t-1}
        if r == 0:
            opening_balance = p0 - (periods - 1) * (p0 / n)
        else:
            opening_balance = p0 * ((1.0 + r) ** n - (1.0 + r) ** (periods - 1)) / ((1.0 + r) ** n - 1.0)

        interest = opening_balance * r
        principal_paid = installment - interest
        closing_balance = np.maximum(0.0, opening_balance - principal_paid)

        return pd.DataFrame({
            "period": periods,
            "opening_balance": np.round(opening_balance, 2),
            "installment": np.round(installment, 2),
            "principal": np.round(principal_paid, 2),
            "interest": np.round(interest, 2),
            "closing_balance": np.round(closing_balance, 2),
        })


class EqualPrincipalLoan(BaseLoan):
    """Constant principal repayment (Rata malejąca — Podgórska Ch. 6.4)."""

    def schedule(self) -> pd.DataFrame:
        n = self.spec.term_months
        r = self.spec.periodic_rate
        p0 = self.spec.principal

        periods = np.arange(1, n + 1)
        principal_paid = np.full(n, p0 / n)
        opening_balance = p0 - (periods - 1) * principal_paid
        interest = opening_balance * r
        installment = principal_paid + interest
        closing_balance = np.maximum(0.0, opening_balance - principal_paid)

        return pd.DataFrame({
            "period": periods,
            "opening_balance": np.round(opening_balance, 2),
            "installment": np.round(installment, 2),
            "principal": np.round(principal_paid, 2),
            "interest": np.round(interest, 2),
            "closing_balance": np.round(closing_balance, 2),
        })
