"""A made-up market, so everything can be tried without a key. Nothing here is market data."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from agent.workspace import Workspace
from engine.calendar import nyse

SYMBOLS = [f"DEMO{c}" for c in "ABCDEFGHIJKL"]
MARKET = "DEMOMKT"
NOTE = "SYNTHETIC: random numbers, not market data. It shows how the tools work, nothing else."


def _bars(symbol: str, days: list[date], moves: np.ndarray, rng) -> pd.DataFrame:
    n = len(days)
    close = 40.0 * np.exp(np.cumsum(moves))
    opens = np.r_[40.0, close[:-1]] * np.exp(rng.normal(0, 0.002, n))
    high = np.maximum(opens, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(opens, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
    return pd.DataFrame(dict(date=[d.isoformat() for d in days], symbol=symbol, open=opens,
                             high=high, low=low, close=close,
                             volume=rng.uniform(1e6, 4e6, n).round())).round(4)  # fmt: skip


def make_demo(ws: Workspace, name: str = "demo", end: date | None = None) -> dict:
    rng, cal = np.random.default_rng(20261225), nyse()
    days = cal.sessions_between(date(2016, 1, 4), end or date(2026, 12, 24))
    market = rng.normal(0.0003, 0.009, len(days))
    frames = [_bars(MARKET, days, market, rng)]
    buys = []
    for i, sym in enumerate(SYMBOLS):
        frames.append(_bars(sym, days, market + rng.normal(0, 0.012, len(days)), rng))
        for k in sorted(rng.choice(np.arange(260, len(days) - 5), 14, replace=False)):
            for who in range(int(rng.integers(1, 4))):
                filed = cal.close_at(days[k + who]).isoformat()
                buys.append(dict(symbol=sym, accepted_at=filed,
                                 accession=f"synthetic-{i}-{k}-{who}", owner=f"synthetic-{i}-{who}",
                                 role="director", trade_date=days[k].isoformat(), shares=2000.0,
                                 price_usd=40.0, value_usd=80_000.0))  # fmt: skip
    return ws.save_dataset(name, pd.concat(frames), symbols=SYMBOLS, benchmark=MARKET,
                           source="synthetic", insider_buys=pd.DataFrame(buys), synthetic=True,
                           notes=[NOTE])  # fmt: skip
