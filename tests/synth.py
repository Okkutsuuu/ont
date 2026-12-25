"""SYNTHETIC fixture builders. Nothing here is market data."""

from __future__ import annotations

from datetime import date

import pandas as pd

from engine.calendar import nyse


def sessions(first: date, n: int) -> list[date]:
    """n NYSE sessions starting at the first session on or after `first`."""
    cal = nyse()
    start = first if cal.is_session(first) else cal.next_session_after(first)
    return [cal.offset(start, i) for i in range(n)]


def sessions_until(last: date, n: int) -> list[date]:
    """n NYSE sessions ending at session `last`."""
    cal = nyse()
    return [cal.offset(last, i) for i in range(-n + 1, 1)]


def bars(symbol: str, days: list[date], closes, opens=None, volume: float = 1e6,
         range_pct: float = 0.01) -> pd.DataFrame:  # fmt: skip
    """Daily bars; open defaults to close; high/low = max/min(open, close) -/+ range_pct."""
    closes = (
        [float(c) for c in closes] if hasattr(closes, "__len__") else [float(closes)] * len(days)
    )
    opens = closes if opens is None else [float(o) for o in opens]
    df = pd.DataFrame({"date": pd.to_datetime(days), "symbol": symbol, "open": opens,
                       "close": closes, "volume": float(volume)})  # fmt: skip
    df["high"] = df[["open", "close"]].max(axis=1) * (1 + range_pct)
    df["low"] = df[["open", "close"]].min(axis=1) * (1 - range_pct)
    return df[["date", "symbol", "open", "high", "low", "close", "volume"]]


def set_bar(df: pd.DataFrame, day: date, **values) -> pd.DataFrame:
    """Override fields of one bar (keeps high/low consistent with open/close)."""
    out = df.copy()
    m = out["date"] == pd.Timestamp(day)
    assert m.sum() == 1, f"no single bar on {day}"
    for k, v in values.items():
        out.loc[m, k] = float(v)
    oc = out.loc[m, ["open", "close"]]
    out.loc[m, "high"] = max(float(out.loc[m, "high"].iloc[0]), float(oc.max(axis=1).iloc[0]))
    out.loc[m, "low"] = min(float(out.loc[m, "low"].iloc[0]), float(oc.min(axis=1).iloc[0]))
    return out
