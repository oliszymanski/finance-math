from datetime import date

import pytest

from finance_math.cashflows import (
    CashFlowStream,
    CashFlowValidationError,
    DatedCashFlowStream,
    GrowingAnnuity,
    LevelAnnuity,
    PaymentTiming,
    Perpetuity,
)
from finance_math.rates import CompoundInterest


class TestCashFlowStream:
    def test_pv_and_npv_match_standard_formula(self) -> None:
        # Year 0: -250, Years 1-5: +100 at 10% -> PV of inflows = 379.08, NPV = 129.08
        inflows = CashFlowStream(
            amounts=(100.0, 100.0, 100.0, 100.0, 100.0), periods=(1, 2, 3, 4, 5)
        )
        regime = CompoundInterest(nominal_rate=0.10, compounding_per_year=1)
        assert inflows.present_value(regime) == pytest.approx(379.08, abs=1e-2)

        project = CashFlowStream.from_sequences([-250.0, 100.0, 100.0, 100.0, 100.0, 100.0])
        assert project.npv(0.10) == pytest.approx(129.08, abs=1e-2)

    def test_future_value_and_irr(self) -> None:
        stream = CashFlowStream.from_sequences([-100.0, 35.0, 33.0, 34.0, 25.0, 16.0])
        assert stream.irr() == pytest.approx(0.1499611, abs=1e-5)

        regime = CompoundInterest(nominal_rate=0.10, compounding_per_year=1)
        fv = stream.future_value(regime)
        pv = stream.present_value(regime)
        assert fv == pytest.approx(pv * (1.10**5))

    def test_duration_payback_and_dataframe(self) -> None:
        stream = CashFlowStream.from_sequences([-100.0, 40.0, 60.0, 50.0])
        assert stream.payback_period() == pytest.approx(2.0)

        bond = CashFlowStream(amounts=(100.0, 1100.0), periods=(1.0, 2.0))
        d_mac = bond.macaulay_duration(0.10)
        d_mod = bond.modified_duration(0.10)
        assert d_mod == pytest.approx(d_mac / 1.10)

        regime = CompoundInterest(nominal_rate=0.10, compounding_per_year=1)
        df = stream.to_dataframe(regime=regime)
        assert list(df.columns) == [
            "period",
            "cash_flow",
            "cumulative_cash_flow",
            "discount_factor",
            "present_value",
            "cumulative_pv",
        ]
        assert df["present_value"].sum() == pytest.approx(stream.present_value(regime))

    def test_validation_errors(self) -> None:
        with pytest.raises(CashFlowValidationError):
            CashFlowStream(amounts=())
        with pytest.raises(CashFlowValidationError):
            CashFlowStream(amounts=(100.0,), periods=(0.0, 1.0))
        with pytest.raises(CashFlowValidationError):
            CashFlowStream(amounts=(100.0,), periods=(-1.0,))
        with pytest.raises(CashFlowValidationError):
            CashFlowStream(amounts=(100.0, 200.0)).irr()


class TestDatedCashFlowStream:
    def test_xirr_benchmark(self) -> None:
        stream = DatedCashFlowStream(
            dates=(
                date(2014, 1, 1),
                date(2014, 3, 3),
                date(2014, 7, 4),
                date(2014, 10, 12),
                date(2014, 12, 25),
            ),
            amounts=(-1000.0, 150.0, 100.0, 50.0, 1000.0),
        )
        assert stream.xirr() == pytest.approx(0.3719, abs=1e-3)

    def test_xnpv_handles_zero_and_negative_rates(self) -> None:
        stream = DatedCashFlowStream(
            dates=(
                date(2014, 6, 30),
                date(2015, 2, 14),
                date(2016, 2, 14),
                date(2017, 2, 14),
                date(2018, 2, 14),
                date(2019, 2, 14),
                date(2020, 2, 14),
            ),
            amounts=(-500.0, 100.0, 300.0, 400.0, 600.0, 800.0, -1800.0),
        )
        # Zero discount rate equals simple sum of cash flows
        assert stream.xnpv(0.0) == pytest.approx(-100.0)
        # Negative discount rate benchmark (-3%)
        assert stream.xnpv(-0.03) == pytest.approx(-194.87, abs=1e-2)

    def test_xirr_multiple_roots_with_explicit_brackets(self) -> None:
        stream = DatedCashFlowStream(
            dates=(
                date(2014, 6, 30),
                date(2015, 2, 14),
                date(2016, 2, 14),
                date(2017, 2, 14),
                date(2018, 2, 14),
                date(2019, 2, 14),
                date(2020, 2, 14),
            ),
            amounts=(-500.0, 100.0, 300.0, 400.0, 600.0, 800.0, -1800.0),
        )
        r1 = stream.xirr(low=0.0, high=0.15)
        r2 = stream.xirr(low=0.25, high=0.50)
        assert r1 == pytest.approx(0.0506, abs=1e-3)
        assert r2 == pytest.approx(0.3877, abs=1e-3)


class TestAnnuities:
    def test_level_annuity_ordinary_and_due(self) -> None:
        ann = LevelAnnuity(payment=1000.0, n_periods=5, timing=PaymentTiming.ORDINARY)
        assert ann.present_value(0.12) == pytest.approx(3604.78, abs=1e-2)
        assert ann.present_value(0.0) == pytest.approx(5000.0)

        ann_due = LevelAnnuity(payment=1000.0, n_periods=5, timing=PaymentTiming.DUE)
        assert ann_due.present_value(0.12) == pytest.approx(3604.78 * 1.12, abs=1e-1)
        assert ann_due.to_cash_flow_stream().npv(0.12) == pytest.approx(ann_due.present_value(0.12))

    def test_growing_annuity_and_r_equals_g_limit(self) -> None:
        ga = GrowingAnnuity(first_payment=1000.0, growth_rate=0.06, n_periods=5)
        assert ga.present_value(0.12) == pytest.approx(4010.91, abs=1e-2)
        assert ga.to_cash_flow_stream().npv(0.12) == pytest.approx(ga.present_value(0.12))

        ga_equal = GrowingAnnuity(first_payment=1000.0, growth_rate=0.08, n_periods=5)
        assert ga_equal.present_value(0.08) == pytest.approx(5000.0 / 1.08)

    def test_perpetuity_constant_and_growing(self) -> None:
        p_const = Perpetuity(first_payment=1000.0)
        assert p_const.present_value(0.12) == pytest.approx(8333.33, abs=1e-2)

        p_grow = Perpetuity(first_payment=1000.0, growth_rate=0.06)
        assert p_grow.present_value(0.12) == pytest.approx(16666.67, abs=1e-2)

        with pytest.raises(CashFlowValidationError):
            p_grow.present_value(0.06)
