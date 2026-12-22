class FinanceMathError(ValueError):
    """Base exception for all validation and numerical errors in finance-math."""


class RateValidationError(FinanceMathError):
    """Raised when interest rate, discount rate, or day-count parameters are invalid."""


class CashFlowValidationError(FinanceMathError):
    """Raised when cash flow schedules, dates, rates, or growth inputs are invalid."""


class LoanValidationError(FinanceMathError):
    """Raised when loan terms, rates, or balloon parameters are invalid."""


class DerivativeValidationError(FinanceMathError):
    """Raised when option, forward, volatility, or maturity parameters are invalid."""
