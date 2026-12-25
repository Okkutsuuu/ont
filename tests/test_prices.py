"""Prices adapter on SYNTHETIC bars: loaders, guard, splits, ADV, data-break checks."""

import io
from datetime import date

import numpy as np
import pandas as pd
import pytest

from engine.calendar import nyse
from engine.guards import GUARDS, GuardError
from engine.prices import (
    Actions,
    PriceHistory,
    adv_usd,
    data_break,
    load_corporate_actions,
    load_prices,
    split_factors,
)
from tests.synth import bars, sessions

LEAD = GUARDS["insider_cluster"]


def _csv(df):
    return df.to_csv(index=False).encode()


def _parquet(df):
    buf = io.BytesIO()
    df.to_parquet(buf)
    return buf.getvalue()


def test_load_csv_and_parquet_and_refusals():
    df = bars("AAA", sessions(date(2014, 1, 2), 5), [10, 11, 12, 13, 14])
    a = load_prices(_csv(df), "p.csv", LEAD)
    b = load_prices(_parquet(df), "p.parquet", LEAD)
    assert a["close"].tolist() == b["close"].tolist() == [10, 11, 12, 13, 14]
    with pytest.raises(ValueError, match="1 duplicate"):
        load_prices(_csv(pd.concat([df, df.iloc[:1]])), "p.csv", LEAD)
    late = bars("AAA", [date(2021, 6, 1)], [10])
    with pytest.raises(GuardError, match="1 of 6 price rows"):
        load_prices(_csv(pd.concat([df, late])), "p.csv", LEAD)


def test_corporate_actions_validation():
    ok = pd.DataFrame({"symbol": ["A", "A"], "date": ["2014-01-06", "2014-01-08"],
                       "action": ["split", "dividend"], "value": [2.0, 0.25]})  # fmt: skip
    assert len(load_corporate_actions(_csv(ok), "ca.csv", LEAD)) == 2
    for action, value in (("merger", 1.0), ("split", 0.0)):
        bad = ok.assign(action=[action, "dividend"], value=[value, 0.25])
        with pytest.raises(ValueError, match="1 rows"):
            load_corporate_actions(_csv(bad), "ca.csv", LEAD)
    with pytest.raises(GuardError):
        load_corporate_actions(_csv(ok.assign(date=["2014-01-06", "2021-06-01"])), "ca.csv", LEAD)
    two = ok.assign(action=["delist", "delist"])
    with pytest.raises(ValueError, match="more than one delist"):
        PriceHistory(bars("A", [date(2014, 1, 6)], [1]), load_corporate_actions(
            _csv(two), "ca.csv", LEAD))  # fmt: skip


def test_split_factors_have_no_lookahead():
    days = sessions(date(2014, 1, 2), 4)
    dates = np.array(days, dtype="datetime64[D]")
    splits = [(days[2], 2.0)]
    assert split_factors(dates, splits, asof=days[1]).tolist() == [1, 1, 1, 1]  # not known yet
    assert split_factors(dates, splits, asof=days[3]).tolist() == [2, 2, 1, 1]


def test_adv_is_as_traded_dollar_volume_and_split_invariant():
    days = sessions(date(2014, 1, 2), 20)
    pre = bars("A", days[:10], 100.0, volume=1000)
    post = bars("A", days[10:], 50.0, volume=2000)  # 2-for-1: price halves, volume doubles
    s = PriceHistory(pd.concat([pre, post])).series("A")
    assert adv_usd(s) == pytest.approx(100_000.0)
    assert np.isnan(adv_usd(s.upto(days[19])))  # only 19 rows before the last day


def test_upto_excludes_the_session_itself():
    days = sessions(date(2014, 1, 2), 5)
    s = PriceHistory(bars("A", days, [1, 2, 3, 4, 5])).series("A")
    assert s.upto(days[3]).close.tolist() == [1, 2, 3]
    assert s.row(days[3]) == 3 and s.row(date(2014, 1, 4)) is None


def test_data_break_checks():
    cal = nyse()
    days = sessions(date(2014, 1, 2), 80)
    lo, hi = days[10], days[69]
    clean = bars("A", days, 20.0)
    assert data_break(PriceHistory(clean).series("A"), lo, hi, cal, Actions()) is None
    jump = clean.copy()
    jump.loc[jump["date"] >= pd.Timestamp(days[45]), "close"] = 40.0  # +100% in one day
    s = PriceHistory(jump).series("A")
    assert data_break(s, lo, hi, cal, Actions()) == ("unexplained one-day move over 50%", days[45])
    assert data_break(s, lo, days[44], cal, Actions()) is None  # window ends before the move
    assert data_break(s, days[45], hi, cal, Actions()) is not None  # prior close is the base
    assert data_break(s, lo, hi, cal, Actions(splits=((days[45], 0.5),))) is None
    gap11 = clean[~clean["date"].isin(pd.to_datetime(days[30:41]))]
    hit = data_break(PriceHistory(gap11).series("A"), lo, hi, cal, Actions())
    assert hit == ("price series gap over 10 sessions", days[40])
    gap10 = clean[~clean["date"].isin(pd.to_datetime(days[30:40]))]
    assert data_break(PriceHistory(gap10).series("A"), lo, hi, cal, Actions()) is None
