"""Prices adapter: as-traded (unadjusted) daily OHLCV per symbol-day, CSV or parquet, plus an
optional corporate-actions file. The engine applies splits and dividends itself.

prices:            date, symbol, open, high, low, close, volume   (as traded, unadjusted)
corporate actions: symbol, date, action, value
    split    value = new shares per old share (2-for-1 = 2.0, 1-for-10 = 0.1); date = ex-date
    dividend value = cash per share as traded; date = ex-date
    delist   value = delist_return (final return from the last close); date = delist_date
ADV = median of as-traded close x unadjusted volume. Missing data is reported, never filled.
Both loaders run the dev/holdout guard before anything else reads the rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from engine.calendar import FIRST_DAY, LAST_DAY, NYSECalendar, nyse
from engine.guards import Guard, check_dates
from engine.observations import ambiguous_headers, read_table

PRICE_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume"]
CA_COLUMNS = ["symbol", "date", "action", "value"]
ACTIONS = {"split", "dividend", "delist"}


class CorporateActionsError(ValueError):
    """A corporate-actions table the loader refuses (a blank, non-finite or out-of-range
    dividend or delist value). The CLI prints REFUSED and exits 2; messages carry counts only."""


class PriceTableError(ValueError):
    """A price table the loader refuses (ambiguous headers, a bar on a non-session). The
    CLIs print REFUSED and exit 2; messages carry counts only."""


def _off_calendar(dates: pd.Series) -> np.ndarray:
    """Dates inside the calendar's coverage that are not NYSE sessions."""
    cal = nyse()
    return np.array([FIRST_DAY <= d <= LAST_DAY and not cal.is_session(d) for d in dates.dt.date],
                    dtype=bool)  # fmt: skip


def _require(df: pd.DataFrame, cols: list[str], what: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{what}: missing columns {missing}")


def written_dates(values: pd.Series) -> pd.Series:
    """Each row's own calendar date as written: the YYYY-MM-DD before any "T" or space (a
    datetime value's own wall-clock date), never shifted by its UTC offset or a UTC conversion.
    The guard has already refused unparseable values."""
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        values = values.dt.tz_localize(None)  # wall-clock time in the value's own offset
    if pd.api.types.is_datetime64_dtype(values):
        return values.dt.normalize()
    text = values.astype(str).str.strip().str.split(r"[T ]", n=1, regex=True).str[0]
    return pd.to_datetime(text, format="ISO8601")


def load_prices(data: bytes, name: str, guard: Guard) -> pd.DataFrame:
    if ambiguous_headers(data, name):
        raise PriceTableError("prices: duplicate or ambiguous column headers; refused")
    df = read_table(data, name)
    _require(df, PRICE_COLUMNS, "prices")
    check_dates(df["date"], guard, "price")
    df = df[PRICE_COLUMNS].copy()
    df["date"] = written_dates(df["date"])
    # a weekend or holiday bar would shift every N-session window (ADV, spread, sizing)
    off = int(_off_calendar(df["date"]).sum())
    if off:
        raise PriceTableError(f"prices: {off} rows dated on a day that is not an NYSE session")
    df["symbol"] = df["symbol"].astype(str)
    dup = int(df.duplicated(["symbol", "date"]).sum())
    if dup:
        raise ValueError(f"prices: {dup} duplicate (symbol, date) rows")
    return df.sort_values(["symbol", "date"], ignore_index=True)


def load_corporate_actions(data: bytes, name: str, guard: Guard) -> pd.DataFrame:
    if ambiguous_headers(data, name):
        raise CorporateActionsError(
            "corporate actions: duplicate or ambiguous column headers; refused"
        )
    df = read_table(data, name)
    _require(df, CA_COLUMNS, "corporate actions")
    check_dates(df["date"], guard, "corporate-action")
    df = df[CA_COLUMNS].copy()
    df["date"] = written_dates(df["date"])
    df["symbol"] = df["symbol"].astype(str)
    # plain numpy floats and bools whatever the column dtype (string, nullable Float64 /
    # Int64, object): a missing value (NaN, pd.NA, None, blank) is NaN and counts as bad, never
    # as an NA mask that sums to 0
    v = pd.to_numeric(df["value"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    act = df["action"].to_numpy(dtype=object, na_value=None)
    bad = sum(a not in ACTIONS for a in act)
    bad += int(((act == "split") & ~(np.isfinite(v) & (v > 0))).sum())
    if bad:
        raise ValueError(f"corporate actions: {bad} rows with an unknown action or bad split")
    # a blank, NaN or infinite amount never reaches cash or P&L (fail closed)
    floor = np.array([{"dividend": 0.0, "delist": -1.0}.get(a, np.nan) for a in act], dtype=float)
    bad = int((~np.isnan(floor) & ~(np.isfinite(v) & (v >= floor))).sum())
    if bad:
        raise CorporateActionsError(
            f"corporate actions: {bad} dividend or delist rows with a blank, non-finite or "
            "out-of-range value (dividend >= 0, delist_return >= -1); refused"
        )
    # the walk applies a split or dividend on the session it is dated: one dated on a weekend or
    # holiday would move the sizing window but never the held position
    trades_on = np.isin(act.astype(str), ["split", "dividend"])
    off = int((_off_calendar(df["date"]) & trades_on).sum())
    if off:
        raise CorporateActionsError(
            f"corporate actions: {off} split or dividend rows dated on a day that is not an NYSE "
            "session; refused"
        )
    twice = int(df[act == "split"].duplicated(["symbol", "date"]).sum())  # would apply twice
    if twice:
        raise CorporateActionsError(
            f"corporate actions: {twice} repeated split rows for a symbol and date; refused"
        )
    df["value"] = v  # the validated numbers: later code never sees a string or pd.NA
    return df.sort_values(["symbol", "date"], ignore_index=True)


@dataclass(frozen=True)
class Series:
    symbol: str
    dates: np.ndarray  # datetime64[D], ascending
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __len__(self) -> int:
        return len(self.dates)

    def upto(self, day: date) -> Series:
        """Rows dated strictly before day: what is known before that session opens."""
        i = int(np.searchsorted(self.dates, np.datetime64(day, "D"), side="left"))
        return Series(self.symbol, *(a[:i] for a in self._arrays()))

    def row(self, day: date) -> int | None:
        i = int(np.searchsorted(self.dates, np.datetime64(day, "D")))
        return i if i < len(self.dates) and self.dates[i] == np.datetime64(day, "D") else None

    def _arrays(self):
        return self.dates, self.open, self.high, self.low, self.close, self.volume


@dataclass(frozen=True)
class Actions:
    splits: tuple[tuple[date, float], ...] = ()
    dividends: tuple[tuple[date, float], ...] = ()
    delist: tuple[date, float] | None = None

    def dates(self) -> set[date]:
        out = {d for d, _ in self.splits} | {d for d, _ in self.dividends}
        return out | ({self.delist[0]} if self.delist else set())


class PriceHistory:
    def __init__(self, prices: pd.DataFrame, actions: pd.DataFrame | None = None, *,
                 split_adjusted: bool = False):  # fmt: skip
        """split_adjusted: the provider already took splits out, so a big overnight move is a real
        one (a crash after bad news) and must count in the results."""
        self.split_adjusted = split_adjusted
        self._series: dict[str, Series] = {}
        for sym, g in prices.groupby("symbol", sort=False):
            cols = [g[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close", "volume")]
            self._series[sym] = Series(sym, g["date"].to_numpy().astype("datetime64[D]"), *cols)
        self._actions: dict[str, Actions] = {}
        if actions is not None:
            for sym, g in actions.groupby("symbol", sort=False):
                rows = [
                    (pd.Timestamp(r.date).date(), r.action, float(r.value)) for r in g.itertuples()
                ]
                delists = [(d, v) for d, a, v in rows if a == "delist"]
                if len(delists) > 1:
                    raise ValueError("corporate actions: more than one delist row for a symbol")
                self._actions[sym] = Actions(
                    tuple((d, v) for d, a, v in rows if a == "split"),
                    tuple((d, v) for d, a, v in rows if a == "dividend"),
                    delists[0] if delists else None,
                )

    def series(self, symbol: str) -> Series | None:
        return self._series.get(symbol)

    def actions(self, symbol: str) -> Actions:
        return self._actions.get(symbol, Actions())


def split_factors(dates: np.ndarray, splits, asof: date) -> np.ndarray:
    """Per-row divisor that puts prices on the share basis of `asof`: the product of split
    ratios with row date < ex-date <= asof (splits after asof are not known yet)."""
    f = np.ones(len(dates))
    for ex, ratio in splits:
        if ex <= asof:
            f[dates < np.datetime64(ex, "D")] *= ratio
    return f


def adv_usd(s: Series, sessions: int = 20) -> float:
    """Median as-traded dollar volume (close x unadjusted volume) over the last `sessions` rows."""
    if len(s) < sessions:
        return float("nan")
    return float(np.median(s.close[-sessions:] * s.volume[-sessions:]))


def data_break(s: Series, start: date, end: date, cal: NYSECalendar, actions: Actions,
               max_gap: int = 10, max_move: float = 0.50) -> tuple[str, date] | None:  # fmt: skip
    """A break in the sessions start..end: a gap > max_gap sessions, or a one-day
    |close return| > max_move with no corporate action that day (each move ending in the
    window, measured from the prior row). Returns (what, session where found) or None.

    Callers pick the window: eligibility reads only sessions before entry (decision time);
    a post-entry window is a flag on the event row and never decides anything."""
    window = cal.sessions_between(start, end)
    if not window:
        return None
    lo = np.datetime64(window[0], "D")
    hi = np.datetime64(window[-1], "D")
    idx = np.flatnonzero((s.dates >= lo) & (s.dates <= hi))
    have = set(s.dates[idx].astype(object))
    run = 0
    for d in window:
        run = 0 if d in have else run + 1
        if run > max_gap:
            return f"price series gap over {max_gap} sessions", d
    if idx.size and idx[0] > 0:
        idx = np.concatenate(([idx[0] - 1], idx))  # the prior close is the base of the first move
    close = s.close[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        big = np.flatnonzero(np.abs(close[1:] / close[:-1] - 1.0) > max_move)
    acts = actions.dates()
    for k in big:
        day = s.dates[idx[k + 1]].astype(object)
        if day not in acts:
            return f"unexplained one-day move over {max_move:.0%}", day
    return None
