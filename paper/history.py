"""What one stock's price did year by year, for "show Tesla over the years".

It takes the first source that has the stock: Twelve Data when its key is set, the prices that come
with a connected Alpaca paper account, or real prices saved on this computer. Made-up prices never
count. Nothing is saved, so looking raises no test's bar.
"""

from __future__ import annotations

import os
from datetime import UTC, date, datetime, timedelta

import pandas as pd

from agent.public_data import DataError, PublicData, clean_symbol
from agent.workspace import Workspace
from paper.broker import PaperAccount, PaperError, Unknown

YEARS = 19  # Twelve Data gives at most 5,000 daily prices at once
NOT_THERE = ("No prices for {stock} yet. There are two free ways to get them. Type `ont account` "
             "to connect an Alpaca paper account, with prices since 2016. Or type `ont key` to "
             "save a Twelve Data key, with up to 19 years.")  # fmt: skip
MADE_UP = " The demo prices on this computer are made up, so they cannot answer this."


def _by_month(daily: pd.DataFrame) -> pd.DataFrame:
    days = daily.assign(date=pd.to_datetime(daily["date"]).dt.tz_localize(None)).sort_values("date")
    return days.groupby(days["date"].dt.to_period("M")).agg(
        first=("date", "first"), last=("date", "last"), open=("open", "first"),
        high=("high", "max"), low=("low", "min"), close=("close", "last"))  # fmt: skip


def _twelve_data(stock: str, account: PaperAccount, ws: Workspace):
    if not os.environ.get("TWELVEDATA_API_KEY", "").strip():
        return None
    start = datetime.now(UTC).date() - timedelta(days=round(YEARS * 365.25))
    return _by_month(PublicData().daily_prices(stock, start)), "Twelve Data"


def _alpaca(stock: str, account: PaperAccount, ws: Workspace):
    bars, everywhere = account.months(stock)
    table = pd.DataFrame(bars).rename(
        columns=dict(t="date", o="open", h="high", l="low", c="close"))  # fmt: skip
    table["date"] = table["date"].str[:10]
    return _by_month(table), "Alpaca" if everywhere else "Alpaca, trades on the IEX exchange only"


def _made_up(stock: str, ws: Workspace):
    """The prices of a stock that only exists in the made-up market."""
    name = next((d["dataset"] for d in ws.datasets() if d["synthetic"] and stock in d["symbols"]),
                None)  # fmt: skip
    if name is None:
        return None
    s = ws.load_dataset(name).history.series(stock)
    daily = pd.DataFrame(dict(date=s.dates, open=s.open, high=s.high, low=s.low, close=s.close))
    return _by_month(daily), f"made up, {name}"


def _saved(stock: str, account: PaperAccount, ws: Workspace):
    real = [d for d in ws.datasets() if not d["synthetic"] and d.get("split_adjusted", True)
            and stock in {*d["symbols"], d["benchmark"]}]  # fmt: skip
    if not real:
        return None
    longest = min(real, key=lambda d: d["first_bar"])["dataset"]
    s = ws.load_dataset(longest).history.series(stock)
    daily = pd.DataFrame(dict(date=s.dates, open=s.open, high=s.high, low=s.low, close=s.close))
    return _by_month(daily), f"your saved prices, {longest}"


def years(months: pd.DataFrame) -> list[dict]:
    """One row a year. A year is measured from the last price of the year before it."""
    rows, before = [], None
    for year, m in months.groupby(months.index.year):
        start, end = before or float(m["open"].iloc[0]), float(m["close"].iloc[-1])
        rows.append(dict(year=int(year), start=round(start, 2), end=round(end, 2),
                         change=round(end / start - 1, 4), low=round(float(m["low"].min()), 2),
                         high=round(float(m["high"].max()), 2)))  # fmt: skip
        before = end
    return rows


def biggest_fall(months: pd.DataFrame) -> dict | None:
    """The deepest way down from a high, and the month it was back there. None: it never fell."""
    top = months["high"].cummax()
    share = months["low"] / top - 1
    low = share.idxmin()
    if not share[low] < 0:
        return None
    high = months["high"][:low].idxmax()
    after = months["high"][low:]
    back = after[(after.index > low) & (after >= top[low])]
    return dict(share=round(float(share[low]), 4), since=f"{high}-01", until=f"{low}-01",
                back=f"{back.index[0]}-01" if len(back) else None)  # fmt: skip


def look_up(stock: str, account: PaperAccount, ws: Workspace) -> dict:
    """Raises DataError with a sentence that says what is missing."""
    stock, problems, unknown = clean_symbol(stock), [], False
    if got := _made_up(stock, ws):
        return _told(stock, *got)
    for source in (_twelve_data, _alpaca, _saved):
        try:
            got = source(stock, account, ws)
        except Unknown:
            unknown = True
            continue
        except PaperError as err:
            if account.connected():  # a missing account is explained below, not a problem
                problems.append(str(err))
            continue
        except DataError as err:
            problems.append(str(err))
            continue
        if got is not None and len(got[0]):
            break
    else:
        if unknown:
            raise DataError(f"Alpaca has no prices for {stock}. Use the stock's ticker, such as "
                            "TSLA for Tesla.")  # fmt: skip
        if any("not available" in p for p in problems):
            raise DataError(f"There are no prices for {stock}. Check its ticker: Tesla is TSLA.")
        if problems:
            raise DataError(f"No prices for {stock}: {'; '.join(problems)}.")
        demo = MADE_UP * any(d["synthetic"] for d in ws.datasets())
        raise DataError(NOT_THERE.format(stock=stock) + demo)
    return _told(stock, *got)


def _told(stock: str, months: pd.DataFrame, name: str) -> dict:
    rows = years(months)
    first, last = months["first"].iloc[0].date(), months["last"].iloc[-1].date()
    start, end = float(months["open"].iloc[0]), float(months["close"].iloc[-1])
    return dict(
        stock=stock, source=name, first=str(first), last=str(last), start=round(start, 2),
        end=round(end, 2), change=round(end / start - 1, 4), years=rows,
        fall=biggest_fall(months),
        starts_late=first > date(first.year, 1, 7),
        ends_early=last < date(last.year, 12, 1) or last.year == datetime.now(UTC).year,
        note="Adjusted for stock splits. Dividends are not included. Past prices don't tell you "
             "what comes next.")  # fmt: skip
