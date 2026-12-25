"""Portfolio, metrics, ideas and walk-forward. SYNTHETIC data only."""

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from engine.account import Account, AccountConfig
from engine.calendar import nyse
from engine.execution import execute
from engine.guards import Guard
from engine.hypotheses.insider_cluster import rank_for_slots
from engine.ideas import IDEAS, IdeaError, Rules, check_params, make_order, signals
from engine.metrics import (
    buy_and_hold,
    evidence,
    judge,
    open_to_open_return,
    performance,
    t_quantile,  # fmt: skip
)
from engine.portfolio import _ranked, run_portfolio
from engine.prices import Actions, PriceHistory
from engine.research import screen, span
from engine.research import test_idea as run_idea
from engine.walkforward import MAX_CONFIGS, Plan, choose, expand, folds
from tests.synth import bars, sessions
from tests.test_speed import _bars

CAL = nyse()
SYMS = [f"S{i}" for i in range(6)]
DAYS = sessions(date(2015, 1, 2), 1800)
OPEN = Guard("test", date(2029, 1, 2), date(2029, 1, 2))


def _frame():
    rng = np.random.default_rng(3)
    return pd.concat([_bars(s, DAYS, rng) for s in ["MKT", *SYMS]], ignore_index=True)


@pytest.fixture(scope="module")
def frame():
    return _frame()


@pytest.fixture(scope="module")
def history(frame):
    return PriceHistory(frame)


def _orders(history, idea="breakout", symbols=SYMS, **params):
    p = check_params(idea, params)
    found = [s for s in signals(idea, p, history, symbols)
             if DAYS[260] < s["release_at"].date() < DAYS[-2]]  # fmt: skip
    return [make_order(s, p, history, Rules()) | {"fold": 1} for s in found]


def test_one_order_alone_gives_the_same_result_as_the_single_event_engine(history):
    guard = Guard("t", DAYS[-1], DAYS[-1])
    checked = 0
    for o in _orders(history)[:60]:
        alone = execute(o, history, Account(), guard)
        ((_, shared),) = run_portfolio([o], history, guard, Account()).outcomes
        assert (shared.status, shared.reason, shared.pnl()) == (
            alone.status, alone.reason, alone.pnl())  # fmt: skip
        assert shared.stop_checks == alone.stop_checks
        checked += alone.status == "filled"
    assert checked >= 5


def test_portfolio_keeps_the_account_rules_and_its_equity_adds_up(history):
    guard, account = Guard("t", DAYS[-1], DAYS[-1]), Account()
    res = run_portfolio(_orders(history, lookback_days=40), history, guard, account)
    assert res.equity["open_positions"].max() > 1  # positions did overlap
    assert res.equity["open_positions"].max() <= 5
    assert res.equity["date"].is_unique and res.equity["date"].is_monotonic_increasing
    net = sum(o.pnl()["net_pnl_usd"] for _, o in res.outcomes if o.pnl())
    assert res.equity["backtest_equity_usd"].iloc[-1] == pytest.approx(1000 + net)


def test_shared_account_halts_on_the_summed_loss_of_all_positions():
    """Three positions each lose $12 on one day: no single one reaches the $30 halt."""
    days = sessions(date(2015, 1, 2), 30)
    e, crash = days[10], days[12]
    px = pd.concat([bars(s, days, [100.0 if d < crash else 95.0 for d in days]) for s in "ABCD"])
    order = dict(decision="order", reason="", hold_sessions=10, stop_pct=0.10, limit_px=200.0,
                 notional_usd=240.0, L=0.10, M=0.0, adv20_usd=1e9, risk_usd=50.0)  # fmt: skip
    # caps off: this test is about the halt, so $240 positions with their true risk must fit
    account = Account(AccountConfig(max_loss_per_trade_usd=50.0, max_open_risk_usd=500.0))
    entries = [order | dict(event_id=s, symbol=s, entry_session=e) for s in "ABC"]
    late = order | dict(event_id="D", symbol="D", entry_session=days[13])
    # a flat history has a zero spread estimate, so the 5 bps floor applies
    long = pd.concat([bars(s, sessions(date(2014, 1, 2), 252), 100.0) for s in "ABCD"])
    history = PriceHistory(pd.concat([long[long["date"] < px["date"].min()], px]))
    res = run_portfolio([*entries, late], history, OPEN, account)
    got = {o.event_id: (o.status, o.reason) for _, o in res.outcomes}
    assert [got[s][0] for s in "ABC"] == ["filled"] * 3
    assert got["D"] == ("no_trade", "halt: entries blocked after a day/week loss limit")


def test_ranking_matches_rank_for_slots():
    rows = [dict(cluster_value_usd=v, n_owners=n, k=i) for i, (v, n) in enumerate(
        [(5, 1), (9, None), (5, 3), (float("nan"), 2), (9, 1), (5, 3)])]  # fmt: skip
    assert [r["k"] for r in _ranked(rows)] == list(rank_for_slots(pd.DataFrame(rows))["k"])


def test_prices_after_a_day_never_change_what_happened_before_it(frame, history):
    cut = DAYS[1100]
    later = frame["date"] > pd.Timestamp(cut)
    poisoned = frame.copy()
    cols = ["open", "high", "low", "close"]
    poisoned.loc[later, cols] = poisoned.loc[later, cols] * 7.0
    guard = Guard("t", DAYS[-1], DAYS[-1])
    seen = []
    for h in (history, PriceHistory(poisoned)):
        res = run_portfolio(_orders(h), h, guard, Account())
        early = [(o.event_id, o.status, o.pnl()) for _, o in res.outcomes
                 if o.exit_session and o.exit_session <= cut]  # fmt: skip
        curve = res.equity[res.equity["date"] <= cut]["backtest_equity_usd"].tolist()
        seen.append((early, curve))
    assert len(seen[0][0]) >= 5 and seen[0] == seen[1]


# --- ideas ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("idea", [k for k, v in IDEAS.items() if v.find])
def test_a_price_signal_does_not_depend_on_later_bars(idea, frame, history):
    p, cut = check_params(idea, None), DAYS[900]
    short = PriceHistory(frame[frame["date"] <= pd.Timestamp(cut)])
    full = [s for s in signals(idea, p, history, SYMS) if s["release_at"].date() <= cut]
    assert full and full == signals(idea, p, short, SYMS)


def test_signal_known_answers():
    days = sessions(date(2015, 1, 2), 60)
    flat = [100.0] * 40
    one = PriceHistory(bars("A", days, flat + [101.0] * 20))
    (s,) = signals("breakout", check_params("breakout", {"lookback_days": 20}), one, ["A"])
    assert s["release_at"] == CAL.close_at(days[40]) and s["cluster_value_usd"] == pytest.approx(
        0.01
    )
    jump = PriceHistory(bars("A", days, flat + [125.0] * 20))
    p = check_params("momentum", {"lookback_days": 20, "min_return": 0.25})
    assert [x["release_at"].date() for x in signals("momentum", p, jump, ["A"])] == [days[40]]
    # the 2-for-1 split that halves the price is not a signal and hides none
    split = pd.DataFrame([dict(symbol="A", date=pd.Timestamp(days[40]), action="split", value=2.0)])
    halved = PriceHistory(bars("A", days, flat + [62.5] * 20), split)
    assert [x["release_at"].date() for x in signals("momentum", p, halved, ["A"])] == [days[40]]


def _buy(day, owner, value=60_000.0, hour=18):
    t = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=hour, tz="America/New_York")
    return dict(symbol="A", accepted_at=t.tz_convert("UTC"), accession=f"{day}-{owner}",
                owner=owner, value_usd=value, trade_date=str(day), shares=value / 10,
                price_usd=10.0)  # fmt: skip


def test_insider_cluster_needs_different_buyers_in_the_window_and_then_rests():
    d = date(2016, 3, 1)
    p = check_params("insider_buying", None)
    buys = [_buy(d, "x"), _buy(d + timedelta(3), "x"), _buy(d + timedelta(40), "y"),
            _buy(d + timedelta(45), "z"), _buy(d + timedelta(50), "w"),
            _buy(d + timedelta(200), "x"), _buy(d + timedelta(201), "y")]  # fmt: skip
    got = signals("insider_buying", p, PriceHistory(bars("A", DAYS[:5], 10.0)), ["A"],
                  pd.DataFrame(buys))  # fmt: skip
    assert [s["release_at"].date() for s in got] == [d + timedelta(45), d + timedelta(201)]
    assert got[0]["n_owners"] == 2 and got[0]["cluster_value_usd"] == 120_000.0
    order = make_order(got[0], p, PriceHistory(bars("A", DAYS, 10.0)), Rules())
    assert order["entry_session"] == CAL.next_session_after(d + timedelta(45))  # filed 18:00


@pytest.mark.parametrize(("idea", "params"), [
    ("nope", None), ("momentum", {"speed": 1}), ("momentum", {"lookback_days": 1000}),
    ("momentum", {"lookback_days": 20.5}), ("momentum", {"min_return": float("nan")}),
    ("momentum", {"stop_pct": 0.01}), ("momentum", {"hold_days": True}),
    ("momentum", {"hold_days": "20"}), ("moving_average_cross", {"fast_days": 90, "slow_days": 50}),
])  # fmt: skip
def test_bad_ideas_are_refused(idea, params):
    with pytest.raises(IdeaError):
        check_params(idea, params)


def test_rules_scale_with_the_account(history):
    small, big = Rules(1000.0), Rules(50_000.0)
    sig = signals("breakout", check_params("breakout", None), history, SYMS)
    s = next(s for s in sig if s["release_at"].date() > DAYS[300])
    a, b = (make_order(s, check_params("breakout", None), history, r) for r in (small, big))
    assert a["decision"] == "order"
    assert b["notional_usd"] == pytest.approx(50 * a["notional_usd"])
    assert b["risk_usd"] <= 0.01 * 50_000 + 1e-6
    with pytest.raises(IdeaError):
        Rules(float("nan"))


# --- metrics -------------------------------------------------------------------------------------


def test_performance_known_answers():
    p = performance(pd.Series([110.0, 99.0, 121.0]), 100.0)
    assert p["total_return"] == pytest.approx(0.21) and p["max_drawdown"] == pytest.approx(-0.10)
    assert p["cagr"] is None and p["sharpe"] is None  # three days say nothing about a year
    year = performance(pd.Series(100 * 1.001 ** np.arange(1, 505)), 100.0)
    assert year["cagr"] == pytest.approx(1.001**252 - 1)
    assert performance(pd.Series([90.0]), 100.0)["max_drawdown"] == pytest.approx(-0.10)


def test_evidence_needs_enough_trades_and_gets_stricter_with_every_try():
    entries = pd.Series([f"{2015 + m // 12}-{m % 12 + 1:02d}-10" for m in range(48)])
    rng = np.random.default_rng(1)
    good = pd.Series(0.01 + rng.normal(0, 0.03, 48))
    assert evidence(good[:20], entries[:20], 1, "x")["verdict"] == "not_enough_data"
    assert evidence(good, pd.Series(["2015-01-05"] * 48), 1, "x")["verdict"] == "not_enough_data"
    one, many = evidence(good, entries, 1, "x"), evidence(good, entries, 5000, "x")
    assert one["verdict"] == "positive_in_backtest" and many["verdict"] == "no_reliable_edge"
    assert evidence(-good, entries, 1, "x")["verdict"] == "negative_in_backtest"
    # one trade per month: the clustered error is the ordinary one (n-1 variance)
    half = one["high"] - one["mean"]  # t with 47 degrees of freedom
    assert half == pytest.approx(2.0117405 * good.std() / np.sqrt(48), rel=1e-5)


def test_buy_and_hold_known_answers():
    days = sessions(date(2015, 1, 2), 6)
    px = pd.concat([bars("A", days, [10, 11, 6, 6, 6, 6]), bars("B", days[2:5], [20, 22, 22])])
    acts = pd.DataFrame([("A", days[2], "split", 2.0), ("A", days[3], "dividend", 0.5),
                         ("B", days[4], "delist", -0.5)],
                        columns=["symbol", "date", "action", "value"])  # fmt: skip
    h = PriceHistory(px, acts)
    got = buy_and_hold(h, ["A", "B"], days[0], days[-1], 200.0).tolist()
    # A: 10 shares, 20 after the split, $10 dividend. B: waits in cash, 5 shares, halves at the end
    assert got == pytest.approx([200, 210, 220, 130 + 110, 130 + 55, 130 + 55])
    assert open_to_open_return(h, "A", days[0], days[5]) == pytest.approx(130 / 100 - 1)
    assert open_to_open_return(h, "A", days[3], days[5]) == pytest.approx(0.0)
    assert open_to_open_return(h, "ZZ", days[0], days[1]) is None
    assert h.actions("ZZ") == Actions()


# --- walk-forward --------------------------------------------------------------------------------


def test_folds_never_overlap_and_training_ends_before_its_test():
    first, last = date(2015, 1, 31), date(2022, 6, 10)
    for anchored in (False, True):
        fs = folds(first, last, Plan(24, 6, anchored), choosing=True)
        assert fs[0].test[0] == date(2017, 1, 31) and fs[-1].test[1] == last
        for a, b in zip(fs[:-1], fs[1:], strict=True):
            assert b.test[0] == a.test[1] + timedelta(1)
        assert all(f.train[1] == f.test[0] - timedelta(1) and f.train[0] >= first for f in fs)
        assert (fs[-1].train[0] == first) == anchored
    alone = folds(first, last, Plan(24, 6), choosing=False)
    assert alone[0].train is None and alone[0].test[0] == first


def test_choosing_never_sees_the_test_window(frame, history):
    configs = expand("breakout", None, {"lookback_days": [40, 126], "hold_days": [5, 40]})
    assert len(configs) == 4
    plan = Plan(24, 12, min_train_trades=5)
    first, last = span(history, SYMS)
    w = folds(first, last, plan, choosing=True)[0]
    bad = frame.copy()
    later = bad["date"] >= pd.Timestamp(w.test[0])
    bad.loc[later, ["open", "high", "low", "close"]] *= np.linspace(1, 90, int(later.sum()))[
        :, None
    ]
    picks = []
    for h in (history, PriceHistory(bad)):
        rows = [[make_order(s, c, h, Rules()) for s in signals("breakout", c, h, SYMS)
                 if first <= s["release_at"].date() < last] for c in configs]  # fmt: skip
        picks.append(choose(configs, rows, w, h, Rules(), plan))
    assert picks[0] == picks[1] and picks[0][1]["chosen_by"] == "best training mean"


def test_grid_limits():
    with pytest.raises(IdeaError, match="limit"):
        expand("breakout", None, {"hold_days": list(range(1, MAX_CONFIGS + 2))})
    with pytest.raises(IdeaError):
        expand("breakout", None, {"hold_days": 5})
    assert len(expand("breakout", {"hold_days": 9}, {"hold_days": [5, 5, 6]})) == 2


def test_study_is_complete_consistent_and_strict_json(history):
    s = run_idea("breakout", history, SYMS, grid={"hold_days": [10, 20]}, benchmark="MKT",
                 plan=Plan(24, 12), earlier_trials=3)  # fmt: skip
    json.dumps(s.summary, allow_nan=False)
    assert s.summary["evidence"]["configurations_tried"] == 5
    assert "not financial advice" in s.summary["disclaimer"]
    closed = s.trades[s.trades["net_pnl_usd"].notna()]
    assert len(closed) == s.summary["trades"]["trades"] > 0
    assert s.equity["backtest_equity_usd"].iloc[-1] == pytest.approx(
        1000 + closed["net_pnl_usd"].sum())  # fmt: skip
    compounded = (1 + s.folds["account_return"]).prod() - 1
    assert compounded == pytest.approx(s.summary["strategy"]["total_return"])
    # each trade was entered in its own fold's test window
    f = s.folds.set_index("fold")
    for t in s.trades.itertuples():
        assert f.loc[t.fold, "test_start"] <= t.entry_session <= f.loc[t.fold, "test_end"]


def test_screen_lists_only_new_signals_sized_for_the_next_open():
    days = sessions(date(2015, 1, 2), 300)
    rng = np.random.default_rng(5)
    wave = 100 + np.abs(rng.normal(0, 0.2, 300))
    old, new = wave.copy(), wave.copy()
    old[290:], new[299] = 110.0, 110.0
    h = PriceHistory(pd.concat([bars("OLD", days, old), bars("NEW", days, new)]))
    out = screen("breakout", h, ["OLD", "NEW"], params={"lookback_days": 100})
    (m,) = out["matches"]
    assert (
        m["symbol"] == "NEW" and m["passes_risk_filters"] and out["data_through"] == str(days[-1])
    )
    assert m["skip_if_open_above_usd"] == pytest.approx(112.2)
    assert m["example_stop_usd"] == pytest.approx(99.0) and 0 < m["example_size_usd"] <= 240


def _crashing(frame, ratio, split_adjusted):
    """The same prices, with an overnight move by `ratio` in the middle of a held trade."""
    calm = run_idea("breakout", PriceHistory(frame, split_adjusted=True), SYMS)
    trade = calm.trades[calm.trades["net_pnl_usd"].notna()].iloc[5]
    day = pd.Timestamp(trade["entry_session"]) + pd.Timedelta(days=4)
    hit = (frame["symbol"] == trade["symbol"]) & (frame["date"] >= day)
    table = frame.copy()
    table.loc[hit, ["open", "high", "low", "close"]] *= ratio
    study = run_idea("breakout", PriceHistory(table, split_adjusted=split_adjusted), SYMS)
    rows = study.trades.set_index("event_id")
    return study.summary, rows.loc[trade["event_id"]]


def test_a_real_crash_counts_as_the_loss_it_was(frame):
    summary, trade = _crashing(frame, 0.7, True)
    assert trade["status"] == "filled" and trade["net_return"] < -0.2
    assert summary["evidence"]["trades_without_result"] == 0
    summary, trade = _crashing(frame, 0.7, False)  # own files: it could be a split
    assert trade["status"] == "unpriced_split"
    assert summary["evidence"]["trades_without_result"] == 1
    _, trade = _crashing(frame, 10.0, True)  # a missed reverse split is no gain
    assert trade["status"] == "unpriced_split"


GOOD = dict(measure="x", trades=95, entry_months=40, error=0.001, mean=0.02)


def test_what_takes_a_good_verdict_away():
    def says(trials=1, **more):
        return judge(GOOD | more, trials)["verdict"]

    assert says() == says(trades_without_result=5) == "positive_in_backtest"
    assert says(trades_without_result=6) == "no_reliable_edge"
    assert says(mean_vs_benchmark=-0.01) == "no_reliable_edge"
    assert says(seen_before=True) == "not_enough_data"
    assert says(error=0.005) == "positive_in_backtest"
    assert says(200, error=0.005) == "no_reliable_edge"  # the same result after 200 tries


def test_results_saved_before_the_error_was_written_down_can_be_judged_again():
    old = dict(measure="x", trades=95, entry_months=40, mean=0.02, low=0.0102, high=0.0298,
               configurations_tried=1)  # fmt: skip
    assert judge(old, 1)["error"] == pytest.approx(0.005, rel=1e-3)
    assert judge(old, 200)["verdict"] == "no_reliable_edge"


@pytest.mark.parametrize("tail, df, t", [  # printed tables of Student's t
    (0.025, 1, 12.706), (0.025, 11, 2.201), (0.005, 11, 3.106), (0.0005, 23, 3.768),
    (0.025, 120, 1.980), (0.1, 3, 1.638)])  # fmt: skip
def test_t_quantiles_match_the_tables(tail, df, t):
    assert t_quantile(tail, df) == pytest.approx(t, abs=6e-4)


def test_pure_luck_rarely_passes_a_long_campaign():
    """The audit's case: 100 ideas without any edge, two years of trades each, judged at the end."""
    rng, wins = np.random.default_rng(4), 0
    entries = pd.Series([f"{2020 + m // 12}-{m % 12 + 1:02d}-10" for m in range(24)] * 2)
    for _ in range(100):
        proofs = [evidence(pd.Series(rng.normal(0, 0.05, 48)), entries, 1, "x") for _ in range(100)]
        wins += any(judge(p, 100)["verdict"] == "positive_in_backtest" for p in proofs)
    assert wins <= 8  # 2.5 expected


def test_a_trade_is_compared_with_the_other_stocks(history):
    study = run_idea("breakout", history, SYMS, benchmark="MKT")
    t = study.trades[study.trades["net_pnl_usd"].notna()].iloc[0]
    peers = [open_to_open_return(history, s, date.fromisoformat(t["entry_session"]),
                                 date.fromisoformat(t["exit_session"])) for s in SYMS]  # fmt: skip
    if len(SYMS) >= 5:
        assert t["peer_return"] == pytest.approx(np.mean(peers))
        assert "average of these stocks" in study.summary["evidence"]["measure"]
