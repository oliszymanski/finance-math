import math

import pytest

from finance_math.derivatives import (
    BinomialTreePricer,
    BlackScholesPricer,
    DerivativeValidationError,
    ForwardContract,
    OptionSpec,
    OptionType,
)


class TestForwardContract:
    def test_theoretical_price_and_contract_value(self) -> None:
        fwd = ForwardContract(
            spot=100.0,
            time_to_maturity=1.0,
            risk_free_rate=0.06,
            dividend_yield=0.02,
        )
        expected_f = 100.0 * math.exp(0.04)
        assert fwd.theoretical_price() == pytest.approx(expected_f)
        assert fwd.contract_value(delivery_price=expected_f, is_long=True) == pytest.approx(
            0.0, abs=1e-10
        )

        long_val = fwd.contract_value(delivery_price=95.0, is_long=True)
        short_val = fwd.contract_value(delivery_price=95.0, is_long=False)
        assert long_val == pytest.approx(-short_val)
        assert long_val > 0.0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"spot": 0.0, "time_to_maturity": 1.0, "risk_free_rate": 0.05},
            {"spot": -10.0, "time_to_maturity": 1.0, "risk_free_rate": 0.05},
            {"spot": 100.0, "time_to_maturity": -0.5, "risk_free_rate": 0.05},
        ],
    )
    def test_invalid_forward_raises(self, kwargs: dict) -> None:
        with pytest.raises(DerivativeValidationError):
            ForwardContract(**kwargs)


class TestBlackScholesPricer:
    def test_merton_benchmark_prices_and_greeks(self) -> None:
        # S=100, X=90, T=0.5, r=6%, q=2%, sigma=35%
        call_spec = OptionSpec(
            spot=100.0,
            strike=90.0,
            time_to_maturity=0.5,
            risk_free_rate=0.06,
            volatility=0.35,
            option_type=OptionType.CALL,
            dividend_yield=0.02,
        )
        put_spec = OptionSpec(
            spot=100.0,
            strike=90.0,
            time_to_maturity=0.5,
            risk_free_rate=0.06,
            volatility=0.35,
            option_type=OptionType.PUT,
            dividend_yield=0.02,
        )
        pricer = BlackScholesPricer()

        call_price = pricer.price(call_spec)
        put_price = pricer.price(put_spec)
        assert call_price == pytest.approx(16.1531, abs=1e-3)
        assert put_price == pytest.approx(4.4882, abs=1e-3)

        # Put-call parity: C - P = S*exp(-qT) - X*exp(-rT)
        lhs = call_price - put_price
        rhs = 100.0 * math.exp(-0.02 * 0.5) - 90.0 * math.exp(-0.06 * 0.5)
        assert lhs == pytest.approx(rhs, abs=1e-9)

        call_greeks = pricer.greeks(call_spec)
        assert call_greeks["delta"] == pytest.approx(0.7284, abs=1e-3)
        assert call_greeks["gamma"] == pytest.approx(0.0131, abs=1e-3)
        assert call_greeks["vega"] == pytest.approx(22.8976, abs=1e-2)
        assert call_greeks["theta"] == pytest.approx(-9.9587, abs=1e-2)
        assert call_greeks["rho"] == pytest.approx(28.3446, abs=1e-2)

        put_greeks = pricer.greeks(put_spec)
        assert put_greeks["delta"] == pytest.approx(-0.2616, abs=1e-3)
        assert put_greeks["gamma"] == pytest.approx(0.0131, abs=1e-3)
        assert put_greeks["vega"] == pytest.approx(22.8976, abs=1e-2)
        assert put_greeks["theta"] == pytest.approx(-6.6984, abs=1e-2)

    def test_zero_maturity_and_zero_volatility_limits(self) -> None:
        pricer = BlackScholesPricer()

        at_expiry_call = OptionSpec(105.0, 100.0, 0.0, 0.05, 0.2, OptionType.CALL)
        at_expiry_put = OptionSpec(105.0, 100.0, 0.0, 0.05, 0.2, OptionType.PUT)
        assert pricer.price(at_expiry_call) == pytest.approx(5.0)
        assert pricer.price(at_expiry_put) == pytest.approx(0.0)

        zero_vol_call = OptionSpec(100.0, 90.0, 1.0, 0.05, 0.0, OptionType.CALL)
        expected = 100.0 - 90.0 * math.exp(-0.05)
        assert pricer.price(zero_vol_call) == pytest.approx(expected)

        with pytest.raises(DerivativeValidationError):
            pricer.greeks(at_expiry_call)

    def test_implied_volatility_round_trip(self) -> None:
        spec = OptionSpec(144.2, 144.0, 0.279452, 0.0008, 0.1522, OptionType.CALL)
        pricer = BlackScholesPricer()
        market_price = pricer.price(spec)

        solved_iv = pricer.implied_volatility(spec, market_price=market_price)
        assert solved_iv == pytest.approx(0.1522, abs=1e-5)

        with pytest.raises(DerivativeValidationError):
            pricer.implied_volatility(spec, market_price=-1.0)
        with pytest.raises(DerivativeValidationError):
            pricer.implied_volatility(spec, market_price=1000.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {
                "spot": 0.0,
                "strike": 100.0,
                "time_to_maturity": 1.0,
                "risk_free_rate": 0.05,
                "volatility": 0.2,
            },
            {
                "spot": 100.0,
                "strike": 0.0,
                "time_to_maturity": 1.0,
                "risk_free_rate": 0.05,
                "volatility": 0.2,
            },
            {
                "spot": 100.0,
                "strike": 100.0,
                "time_to_maturity": -1.0,
                "risk_free_rate": 0.05,
                "volatility": 0.2,
            },
            {
                "spot": 100.0,
                "strike": 100.0,
                "time_to_maturity": 1.0,
                "risk_free_rate": 0.05,
                "volatility": -0.1,
            },
        ],
    )
    def test_invalid_option_spec_raises(self, kwargs: dict) -> None:
        with pytest.raises(DerivativeValidationError):
            OptionSpec(**kwargs)


class TestBinomialTreePricer:
    def test_european_converges_to_black_scholes(self) -> None:
        spec = OptionSpec(100.0, 100.0, 1.0, 0.05, 0.20, OptionType.CALL)
        bs_price = BlackScholesPricer().price(spec)
        bin_price = BinomialTreePricer(steps=250, american=False).price(spec)
        assert bin_price == pytest.approx(bs_price, abs=0.05)

    def test_american_put_ge_european_put(self) -> None:
        spec = OptionSpec(90.0, 100.0, 1.0, 0.08, 0.20, OptionType.PUT)
        eur_put = BinomialTreePricer(steps=150, american=False).price(spec)
        am_put = BinomialTreePricer(steps=150, american=True).price(spec)
        assert am_put >= eur_put

    def test_zero_maturity_and_invalid_steps(self) -> None:
        spec = OptionSpec(95.0, 100.0, 0.0, 0.05, 0.20, OptionType.PUT)
        assert BinomialTreePricer(steps=10).price(spec) == pytest.approx(5.0)

        with pytest.raises(DerivativeValidationError):
            BinomialTreePricer(steps=0)
