"""Hypothesis plug-in interface.

A hypothesis declares its name and required inputs, loads its own signal table through the
dev/holdout guard, and turns a point-in-time View into order rows. It never sees the full price
frame: a View holds only rows dated before the entry session and the corporate actions known
by then (no delistings, no later splits or dividends).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Protocol

import pandas as pd

from engine.costs import CostModel
from engine.guards import Guard
from engine.prices import PriceHistory, Series


class SignalTableError(ValueError):
    """A signal table the loader refuses (missing column, bad value, bad a4_status, a modeled
    row without its note). The CLI prints REFUSED and exits 2; messages carry column names and
    counts only, never row values. Any other ValueError is a programming error."""


ORDER_COLUMNS = [
    "event_id", "symbol", "side", "entry_session", "decision", "reason", "notional_usd",
    "risk_usd", "limit_px", "stop_pct", "hold_sessions",
]  # fmt: skip


@dataclass(frozen=True)
class View:
    decision_time: datetime  # the entry session's open: orders are sized before it
    entry_session: date
    prev_session: date
    signals: pd.DataFrame  # signal rows released at or before decision_time
    _history: PriceHistory
    costs: CostModel = field(default_factory=CostModel)  # the cost model the account will use

    def prices(self, symbol: str) -> Series | None:
        s = self._history.series(symbol)
        return None if s is None else s.upto(self.entry_session)

    def splits(self, symbol: str) -> tuple[tuple[date, float], ...]:
        """Splits with ex-date on or before the entry session (announced ahead of time)."""
        return tuple(x for x in self._history.actions(symbol).splits if x[0] <= self.entry_session)


class Hypothesis(Protocol):
    name: str
    required_inputs: tuple[str, ...]
    release_source: str  # the availability_exclusions source of the signal releases

    def load_signals(self, data: bytes, name: str, guard: Guard) -> pd.DataFrame:
        """Parse the signal table from verified bytes; refuse rows past the guard."""
        ...

    def filter_signals(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Drop rows that are not signals under the registered definition; return the counts."""
        ...

    def signals(self, view: View) -> pd.DataFrame:
        """One row per visible signal with at least ORDER_COLUMNS; decision is order,
        no_trade or unpriced, with the reason."""
        ...


def get(name: str, **config) -> Hypothesis:
    from engine.hypotheses.insider_cluster import InsiderCluster, InsiderClusterConfig

    if name != "insider_cluster":
        raise ValueError(f"unknown hypothesis {name!r}; known: insider_cluster")
    return InsiderCluster(InsiderClusterConfig(**config))
