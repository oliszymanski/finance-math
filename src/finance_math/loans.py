from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd

from finance_math.cashflows import CashFlowStream
from finance_math.rates import RateConverter


class LoanValidationError(ValueError):
    """Raised when loan terms, rates, or balloon parameters are invalid."""


@dataclass(frozen=True)
class LoanSpec:
    """Validated, immutable specification of a fixed-rate installment loan."""

    principal: float
    annual_rate: float
    term_periods: int
    payments_per_year: int = 12

    def __post_init__(self) -> None:
        if self.principal <= 0:
            raise LoanValidationError("principal must be positive.")
        if self.annual_rate < 0:
            raise LoanValidationError("annual_rate cannot be negative.")
        if self.term_periods <= 0:
            raise LoanValidationError("term_periods must be a positive integer.")
        if self.payments_per_year <= 0:
            raise LoanValidationError("payments_per_year must be a positive integer.")

    @property
    def periodic_rate(self) -> float:
        return self.annual_rate / self.payments_per_year


def _build_schedule_df(
    periods: np.ndarray,
    opening_balance: np.ndarray,
    installment: np.ndarray,
    principal_paid: np.ndarray,
    interest: np.ndarray,
    closing_balance: np.ndarray,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "period": periods,
            "opening_balance": np.round(opening_balance, 2),
            "installment": np.round(installment, 2),
            "principal": np.round(principal_paid, 2),
            "interest": np.round(interest, 2),
            "closing_balance": np.round(np.maximum(0.0, closing_balance), 2),
        }
    )


class BaseLoan(ABC):
    """Abstract base class defining a uniform contract for all repayment schedules."""

    def __init__(self, spec: LoanSpec) -> None:
        self.spec = spec

    @abstractmethod
    def schedule(self) -> pd.DataFrame:
        """Return period-by-period amortization schedule."""

    def total_interest(self) -> float:
        return round(float(self.schedule()["interest"].sum()), 2)

    def total_payment(self) -> float:
        return round(float(self.schedule()["installment"].sum()), 2)

    def first_installment(self) -> float:
        return round(float(self.schedule().loc[0, "installment"]), 2)

    def effective_annual_rate(self) -> float:
        """Effective annual rate corresponding to the loan's nominal rate and frequency."""
        return RateConverter.nominal_to_effective(
            nominal_rate=self.spec.annual_rate,
            compounding_per_year=self.spec.payments_per_year,
        )

    def to_cash_flow_stream(self) -> CashFlowStream:
        """Export lender-view cash flows (-principal at t=0, +installments at t=1..n)."""
        df = self.schedule()
        amounts = (-float(self.spec.principal), *df["installment"].astype(float).tolist())
        periods = tuple(float(p) for p in range(0, self.spec.term_periods + 1))
        return CashFlowStream(amounts=amounts, periods=periods)


class AnnuityLoan(BaseLoan):
    """Equal total installments (Rata annuitetowa / stała — Podgórska Ch. 6.3)."""

    def schedule(self) -> pd.DataFrame:
        n = self.spec.term_periods
        r = self.spec.periodic_rate
        p0 = self.spec.principal

        periods = np.arange(1, n + 1)
        if np.isclose(r, 0.0):
            installment = np.full(n, p0 / n)
            opening_balance = p0 - (periods - 1) * (p0 / n)
        else:
            factor = (1.0 + r) ** n
            pmt = p0 * (r * factor) / (factor - 1.0)
            installment = np.full(n, pmt)
            opening_balance = p0 * (factor - (1.0 + r) ** (periods - 1)) / (factor - 1.0)

        interest = opening_balance * r
        principal_paid = installment - interest
        closing_balance = opening_balance - principal_paid

        return _build_schedule_df(
            periods, opening_balance, installment, principal_paid, interest, closing_balance
        )


class EqualPrincipalLoan(BaseLoan):
    """Constant principal repayment (Rata malejąca — Podgórska Ch. 6.4)."""

    def schedule(self) -> pd.DataFrame:
        n = self.spec.term_periods
        r = self.spec.periodic_rate
        p0 = self.spec.principal

        periods = np.arange(1, n + 1)
        principal_paid = np.full(n, p0 / n)
        opening_balance = p0 - (periods - 1) * principal_paid
        interest = opening_balance * r
        installment = principal_paid + interest
        closing_balance = opening_balance - principal_paid

        return _build_schedule_df(
            periods, opening_balance, installment, principal_paid, interest, closing_balance
        )


class InterestOnlyLoan(BaseLoan):
    """Bullet loan: interest paid each period, full principal repaid at maturity (Ch. 6.6)."""

    def schedule(self) -> pd.DataFrame:
        n = self.spec.term_periods
        r = self.spec.periodic_rate
        p0 = self.spec.principal

        periods = np.arange(1, n + 1)
        opening_balance = np.full(n, p0, dtype=float)
        interest = opening_balance * r
        principal_paid = np.zeros(n, dtype=float)
        principal_paid[-1] = p0
        installment = interest + principal_paid
        closing_balance = opening_balance - principal_paid

        return _build_schedule_df(
            periods, opening_balance, installment, principal_paid, interest, closing_balance
        )


class BalloonLoan(BaseLoan):
    """Level-payment loan amortizing down to a lump-sum balloon payment at maturity."""

    def __init__(self, spec: LoanSpec, balloon_amount: float) -> None:
        super().__init__(spec)
        if not (0.0 <= balloon_amount <= spec.principal):
            raise LoanValidationError("balloon_amount must be between 0 and principal.")
        self.balloon_amount = float(balloon_amount)

    def schedule(self) -> pd.DataFrame:
        n = self.spec.term_periods
        r = self.spec.periodic_rate
        p0 = self.spec.principal
        b = self.balloon_amount

        periods = np.arange(1, n + 1)
        if np.isclose(r, 0.0):
            amort_pmt = (p0 - b) / n
            base_installment = np.full(n, amort_pmt)
            opening_balance = p0 - (periods - 1) * amort_pmt
        else:
            factor = (1.0 + r) ** n
            pv_of_balloon = b / factor
            pmt = (p0 - pv_of_balloon) * (r * factor) / (factor - 1.0)
            base_installment = np.full(n, pmt)
            # Balance after t-1 regular payments:
            growth = (1.0 + r) ** (periods - 1)
            opening_balance = p0 * growth - pmt * (growth - 1.0) / r

        interest = opening_balance * r
        principal_paid = base_installment - interest

        # Add final balloon principal lump sum on the last period
        principal_paid[-1] += b
        installment = interest + principal_paid
        closing_balance = opening_balance - principal_paid

        return _build_schedule_df(
            periods, opening_balance, installment, principal_paid, interest, closing_balance
        )
