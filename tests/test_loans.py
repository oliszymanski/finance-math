import numpy as np
import pytest

from finance_math.loans import (
    AnnuityLoan,
    BalloonLoan,
    EqualPrincipalLoan,
    InterestOnlyLoan,
    LoanSpec,
    LoanValidationError,
)


class TestLoanSpec:
    def test_periodic_rate(self) -> None:
        spec = LoanSpec(principal=15_000.0, annual_rate=0.15, term_periods=48, payments_per_year=12)
        assert spec.periodic_rate == pytest.approx(0.0125)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"principal": 0.0, "annual_rate": 0.05, "term_periods": 12},
            {"principal": -1000.0, "annual_rate": 0.05, "term_periods": 12},
            {"principal": 1000.0, "annual_rate": -0.01, "term_periods": 12},
            {"principal": 1000.0, "annual_rate": 0.05, "term_periods": 0},
            {"principal": 1000.0, "annual_rate": 0.05, "term_periods": 12, "payments_per_year": 0},
        ],
    )
    def test_invalid_spec_raises(self, kwargs: dict) -> None:
        with pytest.raises(LoanValidationError):
            LoanSpec(**kwargs)


class TestAnnuityLoan:
    def test_flat_payment_schedule_benchmark(self) -> None:
        # 10,000 at 7% over 6 annual periods -> PMT = 2,097.96
        spec = LoanSpec(principal=10_000.0, annual_rate=0.07, term_periods=6, payments_per_year=1)
        loan = AnnuityLoan(spec)
        df = loan.schedule()

        assert list(df.columns) == [
            "period",
            "opening_balance",
            "installment",
            "principal",
            "interest",
            "closing_balance",
        ]
        assert len(df) == 6
        assert loan.first_installment() == pytest.approx(2097.96, abs=1e-2)
        assert df.loc[0, "interest"] == pytest.approx(700.00, abs=1e-2)
        assert df.loc[0, "principal"] == pytest.approx(1397.96, abs=1e-2)
        assert df.loc[5, "closing_balance"] == pytest.approx(0.0, abs=1e-2)
        assert df["principal"].sum() == pytest.approx(10_000.0, abs=0.05)

    def test_zero_interest_annuity(self) -> None:
        spec = LoanSpec(principal=12_000.0, annual_rate=0.0, term_periods=12, payments_per_year=12)
        loan = AnnuityLoan(spec)
        df = loan.schedule()

        assert loan.first_installment() == pytest.approx(1000.0)
        assert loan.total_interest() == pytest.approx(0.0)
        assert loan.total_payment() == pytest.approx(12_000.0)
        assert df.loc[11, "closing_balance"] == pytest.approx(0.0)

    def test_cash_flow_stream_irr_and_ear(self) -> None:
        spec = LoanSpec(principal=15_000.0, annual_rate=0.12, term_periods=24, payments_per_year=12)
        loan = AnnuityLoan(spec)
        stream = loan.to_cash_flow_stream()

        assert stream.irr() == pytest.approx(0.01, abs=1e-4)
        assert loan.effective_annual_rate() == pytest.approx((1.0 + 0.01) ** 12 - 1.0)


class TestEqualPrincipalLoan:
    def test_constant_principal_and_decreasing_installment(self) -> None:
        spec = LoanSpec(principal=10_000.0, annual_rate=0.07, term_periods=5, payments_per_year=1)
        equal_prin = EqualPrincipalLoan(spec)
        annuity = AnnuityLoan(spec)
        df = equal_prin.schedule()

        assert np.allclose(df["principal"].to_numpy(), 2000.0)
        assert df["installment"].is_monotonic_decreasing
        assert df.loc[0, "interest"] == pytest.approx(700.0)
        assert df.loc[0, "installment"] == pytest.approx(2700.0)
        assert df.loc[4, "closing_balance"] == pytest.approx(0.0)
        assert equal_prin.total_interest() < annuity.total_interest()


class TestInterestOnlyLoan:
    def test_interest_only_bullet_repayment(self) -> None:
        spec = LoanSpec(principal=10_000.0, annual_rate=0.08, term_periods=4, payments_per_year=1)
        loan = InterestOnlyLoan(spec)
        df = loan.schedule()

        assert np.allclose(df["interest"].to_numpy(), 800.0)
        assert np.allclose(df["principal"].iloc[:-1].to_numpy(), 0.0)
        assert df["principal"].iloc[-1] == pytest.approx(10_000.0)
        assert df["installment"].iloc[-1] == pytest.approx(10_800.0)
        assert df["closing_balance"].iloc[-1] == pytest.approx(0.0)
        assert loan.total_interest() == pytest.approx(3200.0)


class TestBalloonLoan:
    def test_boundary_equivalence(self) -> None:
        spec = LoanSpec(principal=50_000.0, annual_rate=0.06, term_periods=12, payments_per_year=12)

        zero_balloon = BalloonLoan(spec, balloon_amount=0.0).schedule()
        annuity = AnnuityLoan(spec).schedule()
        np.testing.assert_allclose(zero_balloon.to_numpy(), annuity.to_numpy(), atol=1e-2)

        full_balloon = BalloonLoan(spec, balloon_amount=50_000.0).schedule()
        bullet = InterestOnlyLoan(spec).schedule()
        np.testing.assert_allclose(full_balloon.to_numpy(), bullet.to_numpy(), atol=1e-2)

    def test_partial_balloon_and_zero_rate(self) -> None:
        spec = LoanSpec(principal=20_000.0, annual_rate=0.06, term_periods=12, payments_per_year=12)
        loan = BalloonLoan(spec, balloon_amount=10_000.0)
        df = loan.schedule()

        assert df["closing_balance"].iloc[-1] == pytest.approx(0.0, abs=1e-2)
        assert df["principal"].sum() == pytest.approx(20_000.0, abs=0.05)

        zero_spec = LoanSpec(
            principal=20_000.0, annual_rate=0.0, term_periods=10, payments_per_year=12
        )
        zero_df = BalloonLoan(zero_spec, balloon_amount=10_000.0).schedule()
        assert zero_df.loc[0, "installment"] == pytest.approx(1000.0)
        assert zero_df["installment"].iloc[-1] == pytest.approx(11_000.0)

    @pytest.mark.parametrize("bad_balloon", [-1.0, 10_001.0])
    def test_invalid_balloon_raises(self, bad_balloon: float) -> None:
        spec = LoanSpec(principal=10_000.0, annual_rate=0.05, term_periods=12)
        with pytest.raises(LoanValidationError):
            BalloonLoan(spec, balloon_amount=bad_balloon)
