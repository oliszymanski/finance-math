from datetime import date

import numpy as np
import pytest

from finance_math.rates import (
    CommercialDiscount,
    CompoundInterest,
    ContinuousInterest,
    DayCountConvention,
    RateConverter,
    RateValidationError,
    SimpleInterest,
)

# ===============================================================================
#   TESTS
# ===============================================================================

# -------------------------------------------------------------------------------
#   TEST: CommercialDiscount
# -------------------------------------------------------------------------------


class TestCommercialDiscount:
    def test_present_and_future_value(self) -> None:
        tbill = CommercialDiscount(discount_rate=0.05)
        # PV = 10_000 * (1 - 0.05 * 0.5) = 9_750
        assert tbill.present_value(10_000.0, 0.5) == pytest.approx(9750.0)
        assert tbill.future_value(9750.0, 0.5) == pytest.approx(10_000.0)

    def test_effective_annual_rate(self) -> None:
        tbill = CommercialDiscount(discount_rate=0.20)
        # r = 0.20 / (1 - 0.20) = 0.25
        assert tbill.effective_annual_rate() == pytest.approx(0.25)

    @pytest.mark.parametrize("bad_rate", [-0.01, 1.0, 1.2])
    def test_invalid_discount_rate_raises(self, bad_rate: float) -> None:
        with pytest.raises(RateValidationError):
            CommercialDiscount(discount_rate=bad_rate)

    def test_horizon_exceeding_maturity_raises(self) -> None:
        tbill = CommercialDiscount(discount_rate=0.25)
        with pytest.raises(RateValidationError):
            tbill.accumulation_factor(4.0)  # d * t = 1.0


# -------------------------------------------------------------------------------
#   TEST: CompoundInterest
# -------------------------------------------------------------------------------


class TestCompoundInterest:
    def test_annual_and_monthly_compounding(self) -> None:
        annual = CompoundInterest(nominal_rate=0.10, compounding_per_year=1)
        assert annual.future_value(1000.0, 2.0) == pytest.approx(1210.0)
        assert annual.effective_annual_rate() == pytest.approx(0.10)

        monthly = CompoundInterest(nominal_rate=0.12, compounding_per_year=12)
        expected_ear = (1.0 + 0.01) ** 12 - 1.0
        assert monthly.effective_annual_rate() == pytest.approx(expected_ear)
        assert monthly.present_value(monthly.future_value(2500.0, 3.0), 3.0) == pytest.approx(
            2500.0
        )

    def test_mixed_simple_for_fractional_period(self) -> None:
        mixed = CompoundInterest(
            nominal_rate=0.10,
            compounding_per_year=1,
            simple_for_fractional_period=True,
        )
        # 2 full years compounded + 0.5 year at simple interest: 1000 * 1.1^2 * (1 + 0.1 * 0.5)
        assert mixed.future_value(1000.0, 2.5) == pytest.approx(1000.0 * 1.21 * 1.05)

    def test_invalid_parameters_raise(self) -> None:
        with pytest.raises(RateValidationError):
            CompoundInterest(nominal_rate=0.05, compounding_per_year=0)
        with pytest.raises(RateValidationError):
            CompoundInterest(nominal_rate=-4.0, compounding_per_year=4)


# -------------------------------------------------------------------------------
#   TEST: ContinuousInterest
# -------------------------------------------------------------------------------


class TestContinuousInterest:
    def test_future_value_present_value_and_ear(self) -> None:
        regime = ContinuousInterest(continuous_rate=0.05)
        expected_fv = 1000.0 * np.exp(0.05 * 3.0)
        assert regime.future_value(1000.0, 3.0) == pytest.approx(expected_fv)
        assert regime.present_value(expected_fv, 3.0) == pytest.approx(1000.0)
        assert regime.effective_annual_rate() == pytest.approx(np.exp(0.05) - 1.0)


# -------------------------------------------------------------------------------
#   TEST: RateConverter
# -------------------------------------------------------------------------------


class TestRateConverter:
    def test_discount_and_simple_round_trip(self) -> None:
        r = RateConverter.discount_to_simple_interest(0.08, 0.5)
        assert r == pytest.approx(0.08 / 0.96)
        assert RateConverter.simple_interest_to_discount(r, 0.5) == pytest.approx(0.08)

    def test_nominal_and_effective_round_trip(self) -> None:
        eff = RateConverter.nominal_to_effective(0.12, 12)
        assert RateConverter.effective_to_nominal(eff, 12) == pytest.approx(0.12)

    def test_effective_and_continuous_round_trip(self) -> None:
        rc = RateConverter.effective_to_continuous(0.08)
        assert RateConverter.continuous_to_effective(rc) == pytest.approx(0.08)

    def test_real_rate_fisher_scalar_and_array(self) -> None:
        assert RateConverter.real_rate(0.10, 0.05) == pytest.approx(0.05 / 1.05)
        res = RateConverter.real_rate(np.array([0.06, 0.08]), np.array([0.02, 0.04]))
        np.testing.assert_allclose(res, [0.04 / 1.02, 0.04 / 1.04])

    def test_average_simple_rate(self) -> None:
        # (0.04 * 1 + 0.08 * 3) / 4 = 0.07
        assert RateConverter.average_simple_rate([0.04, 0.08], [1.0, 3.0]) == pytest.approx(0.07)

    def test_average_compound_rate(self) -> None:
        # sqrt(1.10 * 1.21) - 1
        expected = (1.10 * 1.21) ** 0.5 - 1.0
        assert RateConverter.average_compound_rate([0.10, 0.21], [1.0, 1.0]) == pytest.approx(
            expected
        )

    def test_converter_validation_errors(self) -> None:
        with pytest.raises(RateValidationError):
            RateConverter.discount_to_simple_interest(0.5, 2.0)
        with pytest.raises(RateValidationError):
            RateConverter.simple_interest_to_discount(-1.0, 1.0)
        with pytest.raises(RateValidationError):
            RateConverter.nominal_to_effective(0.05, 0)
        with pytest.raises(RateValidationError):
            RateConverter.effective_to_nominal(0.05, 0)
        with pytest.raises(RateValidationError):
            RateConverter.effective_to_nominal(-1.0, 4)
        with pytest.raises(RateValidationError):
            RateConverter.effective_to_continuous(-1.0)
        with pytest.raises(RateValidationError):
            RateConverter.real_rate(0.05, -1.0)
        with pytest.raises(RateValidationError):
            RateConverter.average_simple_rate([0.05], [1.0, 2.0])
        with pytest.raises(RateValidationError):
            RateConverter.average_compound_rate([-1.0, 0.05], [1.0, 1.0])


# -------------------------------------------------------------------------------
#   TEST: SimpleInterest
# -------------------------------------------------------------------------------


class TestSimpleInterest:
    def test_future_value_present_value_and_interest(self) -> None:
        regime = SimpleInterest(annual_rate=0.06)
        assert regime.future_value(1000.0, 2.5) == pytest.approx(1150.0)
        assert regime.present_value(1150.0, 2.5) == pytest.approx(1000.0)
        assert regime.interest_earned(1000.0, 2.5) == pytest.approx(150.0)
        assert regime.effective_annual_rate() == pytest.approx(0.06)

    def test_vectorized_numpy_input(self) -> None:
        regime = SimpleInterest(annual_rate=0.05)
        horizons = np.array([0.0, 1.0, 2.0])
        np.testing.assert_allclose(regime.future_value(1000.0, horizons), [1000.0, 1050.0, 1100.0])

    def test_invalid_rate_raises(self) -> None:
        with pytest.raises(RateValidationError):
            SimpleInterest(annual_rate=-1.0)

    def test_negative_principal_raises(self) -> None:
        regime = SimpleInterest(annual_rate=0.05)
        with pytest.raises(RateValidationError):
            regime.future_value(-100.0, 1.0)


# -------------------------------------------------------------------------------
#   FUNCTIONS AND CLASSES
# -------------------------------------------------------------------------------


class TestDayCountConvention:
    def test_act_365_year_fraction(self) -> None:
        start = date(2026, 1, 1)
        end = date(2026, 7, 1)  # 181 days (non-leap year)
        assert DayCountConvention.ACT_365.year_fraction(start, end) == pytest.approx(181 / 365.0)

    def test_act_360_year_fraction(self) -> None:
        start = date(2026, 1, 1)
        end = date(2026, 4, 1)  # 90 days
        assert DayCountConvention.ACT_360.year_fraction(start, end) == pytest.approx(90 / 360.0)

    def test_thirty_360_year_fraction(self) -> None:
        start = date(2026, 1, 10)
        end = date(2026, 4, 25)  # 3 * 30 + (25 - 10) = 105 days
        assert DayCountConvention.THIRTY_360.year_fraction(start, end) == pytest.approx(105 / 360.0)

    def test_thirty_360_caps_day_at_30(self) -> None:
        start = date(2026, 1, 31)
        end = date(2026, 3, 31)  # d1=30, d2=30 -> 60 days
        assert DayCountConvention.THIRTY_360.year_fraction(start, end) == pytest.approx(60 / 360.0)

    def test_end_date_before_start_date_raises(self) -> None:
        with pytest.raises(RateValidationError):
            DayCountConvention.ACT_365.year_fraction(date(2026, 5, 10), date(2026, 5, 1))
