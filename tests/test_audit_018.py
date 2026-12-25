"""One small case per problem that made a result wrong or too good.

Each test states the right behaviour, so it fails until its problem is fixed. SYNTHETIC data."""

import json
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from agent import blind, outside, satellite, tools
from agent.workspace import Workspace
from engine.calendar import nyse
from engine.ideas import signals
from engine.metrics import evidence
from engine.prices import PRICE_COLUMNS, PriceHistory
from engine.research import test_idea as run_idea

CAL = nyse()
DAYS = CAL.sessions_between(date(2012, 1, 3), date(2025, 12, 24))


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRM_ENGINE_HOME", str(tmp_path))
    return Workspace()


def _bars(symbol, close, first, volume=5e6):
    opens = np.r_[first, close[:-1]]
    return pd.DataFrame(dict(date=pd.to_datetime(DAYS), symbol=symbol, open=opens,
                             high=np.maximum(opens, close) * 1.003,
                             low=np.minimum(opens, close) * 0.997, close=close,
                             volume=volume))[PRICE_COLUMNS]  # fmt: skip


def _winners(extra_per_day, seed=1, stocks=12):
    """Stocks picked because they did well: they beat the market by a steady amount, plus noise that
    no rule can predict."""
    rng, n = np.random.default_rng(seed), len(DAYS)
    market = rng.normal(0.0003, 0.009, n)
    frames = [_bars("MKT", 100 * np.exp(np.cumsum(market)), 100.0)]
    for i in range(stocks):
        move = market + extra_per_day + rng.normal(0, 0.012, n)
        frames.append(_bars(f"S{i}", 50 * np.exp(np.cumsum(move)), 50.0))
    return pd.concat(frames, ignore_index=True), [f"S{i}" for i in range(stocks)]


# --- the bar against luck ------------------------------------------------------------------------


def _twelve_months(ratio):
    """36 trades in 12 months whose mean is `ratio` times its own standard error."""
    month = np.tile([1.0, -1.0], 6)
    r = np.repeat(month, 3)
    se = np.sqrt(((month * 3) ** 2).sum() * 12 / 11) / 36
    days = pd.Series([f"2020-{m:02d}-{d:02d}" for m in range(1, 13) for d in (3, 10, 17)])
    return pd.Series(r + ratio * se), days


def test_few_months_need_a_higher_bar():
    """With 12 months and 50 tries the 5% bar is 4.4 standard errors (Student t, 11 degrees of
    freedom). The normal value, 3.3, lets seven times too many lucky results through."""
    returns, entries = _twelve_months(3.8)
    assert evidence(returns, entries, 50, "x")["verdict"] == "no_reliable_edge"


def test_an_old_verdict_is_judged_with_todays_count(ws):
    tools.TOOLS["demo_dataset"]()
    run = tools.TOOLS["test_idea"]("demo", "breakout")["run"]
    more = [dict(lookback_days=n) for n in range(20, 60)]
    ws.record_tried("demo", True, "momentum", more, [36, 12, 1000.0])
    assert tools.TOOLS["get_run"](run)["evidence"]["configurations_tried"] == 41


def test_every_new_look_counts(ws):
    """The same settings on other stocks, or with other test windows, are another chance to be
    lucky."""
    tools.TOOLS["demo_dataset"]()
    first = tools.TOOLS["test_idea"]("demo", "breakout", train_months=36)["evidence"]
    again = tools.TOOLS["test_idea"]("demo", "breakout", train_months=36, account_usd=5000.0)
    assert again["evidence"]["configurations_tried"] > first["configurations_tried"]
    assert ws.record_tried("other", True, "breakout", [dict(lookback_days=126)], [36, 12]) > 0


# --- what a trade is compared with ---------------------------------------------------------------


def test_picking_past_winners_is_not_an_edge():
    """Every stock beats the market by about 25% a year, whatever the rule does. Buying on a
    breakout is no better than holding the same stocks, so it must not be called positive."""
    frame, symbols = _winners(0.0009)
    got = run_idea("breakout", PriceHistory(frame, split_adjusted=True), symbols,
                   params=dict(hold_days=40), benchmark="MKT").summary  # fmt: skip
    assert got["evidence"]["verdict"] != "positive_in_backtest"


def test_a_later_split_changes_no_past_trade():
    """The provider divides old prices by every later split. The $5 floor then rejects years in
    which the stock really traded at $50."""
    frame, _ = _winners(0.0, stocks=1)
    split = frame.copy()
    mine = split["symbol"] == "S0"
    split.loc[mine, ["open", "high", "low", "close"]] /= 20
    split.loc[mine, "volume"] *= 20
    entries = [
        t.loc[t["status"] == "filled", "entry_session"].tolist()
        for t in (run_idea("breakout", PriceHistory(f, split_adjusted=True), ["S0"],
                           params=dict(lookback_days=20), benchmark="MKT").trades
                  for f in (frame, split))]  # fmt: skip
    assert len(entries[0]) > 30 and entries[1] == entries[0]


# --- known before it was public ------------------------------------------------------------------


@pytest.mark.parametrize(("tuesday", "published"), [
    ("2013-10-01", "2013-10-25"),  # CFTC release 6745-13
    ("2023-01-31", "2023-02-24")])  # CFTC release 8662-23, after the ION attack  # fmt: skip
def test_late_futures_reports_are_not_known_early(tuesday, published):
    class Data:
        def open_json(self, *_):
            return [dict(report_date_as_yyyy_mm_dd=f"{tuesday}T00:00:00.000", open_interest_all="9",
                         noncomm_positions_long_all="5",
                         noncomm_positions_short_all="3")]  # fmt: skip

    class Downloads:
        table = staticmethod(lambda _, load: load())

    fetch = outside.Fetch(Data(), Downloads(), date(2025, 1, 1), None)
    got = outside.SOURCES["futures_positions"].read(fetch, "X", "067651", date(2012, 1, 1))
    assert got["known_at"].iloc[0][:10] >= published


def test_ship_counts_start_when_the_site_did():
    """PortWatch opened on 15 November 2023 and filled in 2019 to 2023 afterwards: nobody could
    act on those numbers at the time."""

    class Data:
        def open_json(self, *_):
            days = pd.date_range("2021-03-01", "2021-03-14")
            return dict(features=[dict(attributes=dict(date=f"{d:%Y-%m-%d}", n_total=70))
                                  for d in days])  # fmt: skip

    class Downloads:
        table = staticmethod(lambda _, load: load())

    fetch = outside.Fetch(Data(), Downloads(), date(2025, 1, 1), None)
    got = outside.SOURCES["ship_calls"].read(fetch, "X", "chokepoint1", date(2021, 1, 1))
    assert got.empty or got["known_at"].min() >= "2023-11-15"


# --- signals that are not there ------------------------------------------------------------------


def test_the_brightness_jump_of_february_2022_is_left_out():
    """ESA added 1000 to every pixel value on 25 January 2022, and until late February the archive
    did not take it out: every place looks 0.1 brighter. Measured live at five places."""
    key = "sentinel-s2-l2a-cogs/11/S/LT/2022/{m}/S2B_11SLT_{d}_0_L2A/SCL.tif"
    page = "".join(
        f"<Key>{key.format(m=int(d[4:6]), d=d)}</Key>"
        f"<LastModified>{d[:4]}-{d[4:6]}-{d[6:]}T22:00:00.000Z</LastModified>"
        for d in ("20220207", "20220212")).encode()  # fmt: skip

    class Data:
        def open_bytes(self, *_, **__):
            return page

    assert satellite.scenes(Data(), satellite.Place(33.74, -118.26), 2022, 2) == []


def test_one_purchase_filed_twice_is_one_buyer():
    """A fund and its manager often report the same shares: once alone, once together."""
    filed = [datetime(2020, 3, 2, 21, tzinfo=UTC), datetime(2020, 3, 3, 21, tzinfo=UTC)]
    buys = pd.DataFrame(dict(symbol="S0", accepted_at=pd.to_datetime(filed, utc=True),
                             accession=["a", "b"], owner=["7", "7+8"], role="10% owner",
                             trade_date="2020-03-02", shares=1e4, price_usd=10.0,
                             value_usd=1e5))  # fmt: skip
    params = dict(min_buyers=2, window_days=30, min_value_usd=1e5, cooldown_days=90)
    assert signals("insider_buying", params, None, ["S0"], insider_buys=buys) == []


# --- the blind test ------------------------------------------------------------------------------


def test_the_same_answer_to_everything_is_not_skill(ws):
    frame, symbols = _winners(0.0009)
    ws.save_dataset("winners", frame, symbols=symbols, benchmark="MKT", source="synthetic",
                    synthetic=True)  # fmt: skip
    folder = blind.make_exam(ws, "winners", [], 20, 1, dict(practice=10, check=10, final=120))
    asked = [q for q in json.loads((folder / "exam.json").read_text())["questions"]
             if q["set"] == "final"]  # fmt: skip
    got = blind.score(asked, {q["id"]: dict(chance=0.6, ticker="") for q in asked})
    assert got["evidence"]["verdict"] != "positive_in_backtest"


@pytest.mark.parametrize(("guess", "symbol"), [
    ("AAPL (Apple)", "AAPL"), ("NASDAQ:AAPL", "AAPL"), ("Probably AAPL", "AAPL"),
    ("GOOG", "GOOGL"), ("DE or AGCO", "DE")])  # fmt: skip
def test_a_recognised_stock_is_noticed_however_it_is_written(ws, guess, symbol):
    folder, key = ws.home / "blind" / "exam", "a" * 32
    folder.mkdir()
    (folder / f"{key}.ticket.json").write_text(json.dumps(dict(questions=["q"])))
    answer = dict(question="q", chance=90, ticker_guess=guess)
    assert blind.blind_submit(key, [answer], [blind._page_code(key, 1)]) == dict(received=1)
    saved = json.loads((folder / f"{key}.answers.json").read_text())
    got = blind.score([dict(id="q", symbol=symbol, entry="2020-01-02", excess=0.1)], saved)
    assert got["recognised"] == 1


def test_lessons_that_made_it_worse_are_not_passed_on(ws):
    folder = ws.home / "blind" / "20260101T000000"
    folder.mkdir()
    (folder / "result.json").write_text(json.dumps(dict(
        synthetic=False, lessons="Always say 60.", final_without_lessons=dict(gain=0.01),
        final=dict(gain=-0.02, evidence=dict(verdict="positive_in_backtest")))))  # fmt: skip
    assert blind.proven_lessons(ws) is None


def test_two_series_of_one_source_are_both_shown(ws):
    tools.TOOLS["demo_dataset"]()
    days, rng = pd.date_range("2016-01-03", "2020-05-24", freq="7D"), np.random.default_rng(1)
    for name in ("crude", "copper"):
        ws.save_series(name, pd.DataFrame(dict(
            symbol="DEMOA", observed_on=days.strftime("%Y-%m-%d"),
            value=rng.normal(50, 5, len(days)),
            known_at=[(d + pd.Timedelta(days=6)).tz_localize("UTC").isoformat() for d in days])),
            source="futures_positions", notes=[], synthetic=True)  # fmt: skip
    shown = blind.facts(ws.load_dataset("demo"), {n: ws.load_series(n) for n in
                                                  ("crude", "copper")},
                        "DEMOA", date(2020, 6, 1))  # fmt: skip
    numbers = shown["public_numbers_last_6_readings_in_standard_deviations_from_usual"]
    assert len(numbers) == 2
