"""Known-answer cost fixtures and cash-account rules (SYNTHETIC values, labelled backtest)."""

import math
from datetime import date

import pytest

from engine.account import Account, AccountConfig
from engine.costs import CostModel, corwin_schultz, half_spread_at
from engine.prices import PriceHistory
from tests.synth import bars, sessions, set_bar

FREE = CostModel(slippage_bps=0.0, half_spread_floor_bps=0.0)
BIG_ADV = 1e9


def test_round_trip_costs_known_answer():
    # entry open 50.00, 4 shares, half-spread 5 bps, slippage 10 bps, $1 commission per order
    cm = CostModel(commission_per_order_usd=1.0, slippage_bps=10.0)
    buy = cm.fill("buy", 50.0, 4.0, half_spread_bps=5.0)
    assert (buy.gross_usd, buy.half_spread_usd, buy.slippage_usd) == pytest.approx((200, 0.1, 0.2))
    assert buy.cash_usd == pytest.approx(-201.30)
    sell = cm.fill("sell", 55.0, 4.0, half_spread_bps=5.0)
    assert (sell.half_spread_usd, sell.slippage_usd) == pytest.approx((0.11, 0.22))
    assert sell.cash_usd == pytest.approx(218.67)
    assert buy.cash_usd + sell.cash_usd == pytest.approx(17.37)  # net P&L, backtest
    assert buy.costs_usd + sell.costs_usd == pytest.approx(2.63)
    double = CostModel(commission_per_order_usd=1.0, slippage_bps=10.0, cost_multiplier=2.0)
    assert double.fill("buy", 50.0, 4.0, 5.0).costs_usd == pytest.approx(2 * buy.costs_usd)


def test_corwin_schultz_known_answer_and_half_spread_rule():
    # flat 2-day range H=101 L=99: alpha = ln(101/99), S = 2(e^a-1)/(1+e^a) = 0.02 exactly
    s = corwin_schultz([101, 101], [99, 99], [100, 100])
    assert s == pytest.approx(0.02, abs=1e-12)
    assert CostModel().half_spread_bps(s) == pytest.approx(100.0)  # 0.5 x CS
    assert CostModel(cs_factor=1.0).half_spread_bps(s) == pytest.approx(200.0)  # configurable
    assert CostModel().half_spread_bps(0.0001) == pytest.approx(5.0)  # 0.05% floor binds
    assert math.isnan(CostModel().half_spread_bps(corwin_schultz([101], [99], [100])))
    trend = corwin_schultz([101, 103, 105, 107], [99, 101, 103, 105], [100, 102, 104, 106])
    assert trend >= 0.0  # negative pair estimates are floored at 0


def test_entry_side_half_spread_known_answer_cs_factor_half():
    # SYNTHETIC flat close 100 with H/L = 100 x (1 +- 0.00319): every two-day pair gives
    # CS = 2(H-L)/(H+L) = 0.00638 (full spread), so h = 0.5 x 63.8 = 31.9 bps
    days = sessions(date(2014, 1, 2), 40)
    df = set_bar(bars("SYN", days, 100.0, range_pct=0.00319), days[30], high=150.0, low=50.0)
    s = PriceHistory(df).series("SYN")
    assert half_spread_at(CostModel(), s, days[30], ()) == pytest.approx(31.9)
    assert half_spread_at(CostModel(cs_factor=1.0), s, days[30], ()) == pytest.approx(63.8)
    # the fill day's own bar is not in its window; the next day's window does include it
    assert half_spread_at(CostModel(), s, days[31], ()) != pytest.approx(31.9, abs=0.5)
    flat = PriceHistory(bars("SYN", days, 100.0, range_pct=0.0004)).series("SYN")
    assert half_spread_at(CostModel(), flat, days[30], ()) == pytest.approx(5.0)  # 4 bps < floor


def test_margin_not_implemented():
    with pytest.raises(NotImplementedError):
        Account(AccountConfig(account_type="margin"))


def _buy(acct, day, symbol="AAA", price=100.0, notional=100.0, risk=10.0, adv=BIG_ADV, **kw):
    # FREE costs: the account's own risk is notional x L, so L = risk / notional matches; the
    # stop is 10% and M = L - 0.10 >= 0 (L = stop_pct + M)
    stop = risk / notional
    return acct.buy(day=day, symbol=symbol, ref_price=price, notional_usd=notional,
                    risk_usd=risk, stop_distance=stop, stop_pct=0.10, M=max(0.0, stop - 0.10),
                    adv_usd=adv, half_spread_bps=0.0, **kw)  # fmt: skip


def test_short_rejected_and_logged():
    acct = Account(costs=FREE)
    assert _buy(acct, date(2019, 5, 15), side="short") is None
    assert acct.sell(day=date(2019, 5, 15), symbol="AAA", ref_price=10, half_spread_bps=0,
                     reason="x") is None  # fmt: skip
    assert len(acct.audit.rejections("no_shorting")) == 2
    assert acct.settled_usd == 1000.0


def test_good_faith_violation_blocked_until_settlement():
    acct = Account(AccountConfig(starting_cash_usd=150.0), costs=FREE)
    d1, d2, d3 = date(2019, 5, 14), date(2019, 5, 15), date(2019, 5, 16)
    assert _buy(acct, d1) is not None  # settled 150 -> 50
    acct.sell(day=d2, symbol="AAA", ref_price=100.0, half_spread_bps=0, reason="t")
    assert acct.settled_usd == 50.0 and acct.unsettled_usd == 100.0
    assert _buy(acct, d2, symbol="BBB", notional=75.0) is None  # needs unsettled proceeds
    assert acct.audit.rejections("good_faith_violation_blocked")
    assert _buy(acct, d3, symbol="BBB", notional=75.0) is not None  # T+1: settled on d3


def test_t_plus_one_skips_weekend_and_holiday():
    acct = Account(costs=FREE)
    _buy(acct, date(2015, 4, 1))
    acct.sell(day=date(2015, 4, 2), symbol="AAA", ref_price=100.0, half_spread_bps=0, reason="t")
    assert acct.pending[0][0] == date(2015, 4, 6)  # Good Friday and the weekend skipped


def test_risk_caps():
    acct = Account(AccountConfig(max_positions=10), costs=FREE)
    assert _buy(acct, date(2019, 5, 15), risk=10.01) is None
    assert acct.audit.rejections("max_loss_per_trade")
    for i in range(5):
        assert _buy(acct, date(2019, 5, 15), symbol=f"S{i}", notional=90.0, risk=9.0) is not None
    assert _buy(acct, date(2019, 5, 15), symbol="S5", notional=90.0, risk=9.0) is None  # 54 > 50
    assert acct.audit.rejections("open_risk_cap")
    assert (
        _buy(acct, date(2019, 5, 15), symbol="S6", notional=50.0, risk=5.0) is not None
    )  # 50 == cap


def test_liquidity_cap():
    acct = Account(costs=FREE)  # 1% of ADV
    assert _buy(acct, date(2019, 5, 15), adv=9_000.0) is None  # $100 > 1% of $9,000
    assert acct.audit.rejections("liquidity_cap")
    assert _buy(acct, date(2019, 5, 15), adv=10_000.0) is not None


def test_fractional_flag_per_instrument():
    acct = Account(AccountConfig(whole_share_symbols=frozenset({"WHL"})), costs=FREE)
    assert _buy(acct, date(2019, 5, 15), symbol="FRC", price=70.0).shares == (
        pytest.approx(100 / 70)
    )
    fill = _buy(acct, date(2019, 5, 15), symbol="WHL", price=30.0)
    assert fill.shares == 3 and acct.positions["WHL"].risk_usd == pytest.approx(10 * 90 / 100)
    assert _buy(acct, date(2019, 5, 15), symbol="WHL2", price=70.0, notional=40.0,
                ) is not None  # fractional by default  # fmt: skip
    acct2 = Account(AccountConfig(fractional_default=False), costs=FREE)
    assert _buy(acct2, date(2019, 5, 15), price=70.0, notional=40.0) is None
    assert acct2.audit.rejections("whole_share_rounding")


def test_day_halt_blocks_next_session():
    acct = Account(costs=FREE)
    d = [date(2019, 5, 13), date(2019, 5, 14), date(2019, 5, 15)]
    _buy(acct, d[0], price=50.0)  # 2 shares at 50
    assert acct.mark(d[0], {"AAA": 35.0}) == pytest.approx(970.0)  # -$30 = -3%
    assert _buy(acct, d[1], symbol="BBB") is None
    assert acct.audit.rejections("halt")
    assert _buy(acct, d[2], symbol="BBB") is not None


def test_week_halt_blocks_rest_of_iso_week():
    acct = Account(costs=FREE)
    mon, tue, wed, thu, nxt_mon = (date(2019, 5, d) for d in (13, 14, 15, 16, 20))
    _buy(acct, mon, notional=96.0, price=40.0)  # 2.4 shares
    for day, close in ((mon, 30.0), (tue, 20.0), (wed, 15.0)):  # -24, -24, -12 = -6%
        acct.mark(day, {"AAA": close})
    assert not acct.audit.rejections() and len([r for r in acct.audit.records
                                                if r["kind"] == "halt"]) == 1  # fmt: skip
    assert _buy(acct, thu, symbol="BBB") is None
    assert _buy(acct, nxt_mon, symbol="BBB") is not None


def test_halts_are_fixed_dollars_not_percent_of_equity():
    # day halt $30 / week halt $60, fixed: at $1,100 equity 3%
    # would be $33 and 6% $66, so the old % rule would not halt in any case below
    cfg = AccountConfig(starting_cash_usd=1100.0)
    mon, tue, wed, thu = (date(2019, 5, d) for d in (13, 14, 15, 16))
    for close, halted in ((35.0, True), (35.005, False)):  # 2 shares: -$30.00 / -$29.99
        acct = Account(cfg, costs=FREE)
        _buy(acct, mon, price=50.0)
        day_pnl = acct.mark(mon, {"AAA": close}) - 1100.0
        assert day_pnl == pytest.approx(-30.0 if halted else -29.99, abs=1e-9)
        assert (_buy(acct, tue, symbol="BBB") is None) == halted
    for wed_close, halted in ((15.0, True), (40.0 - 59.99 / 2.4, False)):  # 2.4 shares
        acct = Account(cfg, costs=FREE)
        _buy(acct, mon, notional=96.0, price=40.0)
        for day, close in ((mon, 30.0), (tue, 20.0), (wed, wed_close)):  # -24, -24, -12/-11.99
            equity = acct.mark(day, {"AAA": close})
        assert equity - 1100.0 == pytest.approx(-60.0 if halted else -59.99, abs=1e-9)
        assert (_buy(acct, thu, symbol="BBB") is None) == halted


def test_sizing_59_89_in_the_1x_and_2x_runs():
    # M = 0.0502 -> L = 0.1502, entry
    # half-spread 31.9 bps, slippage 10 bps/side. Old sizing $10 / L = $66.578 lost $10.50.
    L = 0.1502
    old = 10 / L
    assert old * L + old * 0.00419 + old * (1 - L) * 0.00399 == pytest.approx(10.5047, abs=1e-4)
    # N = 10 / (L + 4 x (h + 0.10%)) = 10 / (0.1502 + 0.01676) = $59.8946 in EVERY
    # run; the run's cost multiplier never reaches the sizing
    for m, realized in ((1.0, 9.450210), (2.0, 9.904253)):
        cm = CostModel(cost_multiplier=m)
        n = cm.size_for_risk(10.0, L, 31.9)
        assert n == pytest.approx(59.894586, abs=1e-6) and round(n, 2) == 59.89
        assert cm.round_trip_risk(n, L, 31.9) == pytest.approx(10.0)
        # stop loss + P&L costs at this run's m, realized exit spread 29.9 bps: below $10
        p_in, p_out = m * 0.00419, m * 0.00399
        assert n * L + n * p_in + n * (1 - L) * p_out == pytest.approx(realized, abs=1e-6)


def test_r10_sizing_max_notional_and_a_hand_computed_case():
    for m in (1.0, 2.0):
        cm = CostModel(cost_multiplier=m)
        # M = 0, h = 0.05% floor: 10 / (0.10 + 4 x 0.0015) = $94.34, the largest possible N
        assert cm.size_for_risk(10.0, 0.10, 5.0) == pytest.approx(94.339623, abs=1e-6)
        # M = 0.03, h = 20 bps: 10 / (0.13 + 4 x 0.0030) = 10 / 0.142 = $70.4225
        assert cm.size_for_risk(10.0, 0.13, 20.0) == pytest.approx(70.422535, abs=1e-6)
        assert cm.round_trip_risk(70.422535, 0.13, 20.0) == pytest.approx(10.0, abs=1e-6)


def test_round_trip_risk_with_commission_at_the_sizing_multiplier():
    # c = 4 x (5 + 10) bps = 0.006; commissions: 2 orders x $1 x 2 = $4 (sizing m), any run
    for m in (1.0, 2.0):
        cm = CostModel(commission_per_order_usd=1.0, cost_multiplier=m)
        assert cm.round_trip_risk(100.0, 0.10, 5.0) == pytest.approx(10 + 0.6 + 4)
        n = cm.size_for_risk(10.0, 0.10, 5.0)
        assert n == pytest.approx(6 / 0.106)
        assert cm.round_trip_risk(n, 0.10, 5.0) == pytest.approx(10.0)
    assert CostModel(commission_per_order_usd=3.0).size_for_risk(10.0, 0.10, 5.0) == 0.0


def _raw_buy(acct, notional, risk, stop=0.10, hs=5.0, symbol="AAA", **kw):
    kw = dict(stop_pct=0.10, M=max(0.0, stop - 0.10)) | kw
    return acct.buy(day=date(2019, 5, 15), symbol=symbol, ref_price=100.0, notional_usd=notional,
                    risk_usd=risk, stop_distance=stop, adv_usd=BIG_ADV, half_spread_bps=hs,
                    **kw)  # fmt: skip


def test_account_computes_its_own_risk():
    # $900 notional, caller says risk_usd = 1. Account's own risk on the sizing
    # basis at a 10% stop, 5 bps half-spread + 10 bps slippage: 900 * (0.10 + 0.006) = $95.40
    acct = Account()
    assert acct.costs.round_trip_risk(900.0, 0.10, 5.0) == pytest.approx(95.40)
    assert _raw_buy(acct, 900.0, 1.0) is None
    assert acct.audit.rejections("risk_understated")
    assert _raw_buy(acct, 900.0, 95.40) is None  # honest risk: over the $10 per-trade cap
    assert acct.audit.rejections("max_loss_per_trade")
    assert _raw_buy(acct, 900.0, 1.0, stop=0.0) is None
    assert acct.audit.rejections("invalid_stop_distance")
    assert not acct.positions and acct.settled_usd == 1000.0


@pytest.mark.parametrize("m", [1.0, 2.0])
def test_r10_sized_orders_pass_the_account_and_fill_the_50_open_risk(m):
    # five full orders ($94.34 at L = 0.10, h = 5 bps) carry $10.00 each incl. costs in the
    # base and the 2x run: open risk reaches $50 exactly; a sixth idea is rejected
    acct = Account(AccountConfig(max_positions=6), costs=CostModel(cost_multiplier=m))
    n = acct.costs.size_for_risk(10.0, 0.10, 5.0)
    for k in range(5):
        assert _raw_buy(acct, n, 10.0, symbol=f"S{k}") is not None
    assert acct.open_risk_usd == pytest.approx(50.0)
    assert _raw_buy(acct, 1.0, 0.106, symbol="S5") is None
    assert acct.audit.rejections("open_risk_cap")


def test_account_recomputes_l_and_never_trusts_the_callers_stop_distance():
    acct = Account()
    nan, inf = float("nan"), float("inf")
    assert _raw_buy(acct, 900.0, 900.0 * 0.0061, stop=0.0001, M=0.0) is None  # the L1 repro
    for bad in (nan, inf):
        assert _raw_buy(acct, 50.0, 10.0, stop=bad, M=0.0) is None
    assert len(acct.audit.rejections("invalid_stop_distance")) == 3
    assert _raw_buy(acct, 50.0, 10.0, stop=0.15, M=0.02) is None  # >= 0.10 but != 0.10 + M
    assert acct.audit.rejections("stop_distance_mismatch")
    for m in (None, nan, -0.01):  # missing, NaN, negative M: fail closed
        assert _raw_buy(acct, 50.0, 10.0, M=m) is None
    assert len(acct.audit.rejections("invalid_M")) == 3
    assert _raw_buy(acct, 50.0, 10.0, stop=0.05, stop_pct=0.05, M=0.0) is None  # below 10%
    assert _raw_buy(acct, 50.0, 10.0, stop_pct=None) is None
    assert len(acct.audit.rejections("invalid_stop_pct")) == 2
    assert not acct.positions and acct.settled_usd == 1000.0
    # the matching L = 0.10 + M is accepted and sizes as before: $94.34 and $59.89
    n = acct.costs.size_for_risk(10.0, 0.10, 5.0)
    assert round(n, 2) == 94.34 and _raw_buy(acct, n, 10.0, M=0.0) is not None
    n = acct.costs.size_for_risk(10.0, 0.1502, 31.9)
    assert round(n, 2) == 59.89
    assert _raw_buy(acct, n, 10.0, stop=0.1502, M=0.0502, hs=31.9, symbol="BBB") is not None
    fill = [r for r in acct.audit.records if r["kind"] == "fill"][-1]
    assert (fill["M"], fill["M_source"]) == (0.0502, "M caller-supplied")
