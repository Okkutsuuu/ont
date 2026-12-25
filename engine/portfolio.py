"""Many orders through one cash account, session by session (backtest only).

Each order is an engine.execution.execute_steps loop paused before every open and close. A session
runs in this order, so nothing sees a price before it existed:
  1. open: positions already held act first (splits, dividends, exits decided at the last close);
  2. open: new entries, best-ranked first (rank_for_slots), while the account has room;
  3. close: stop checks and delistings;
  4. the account is marked once, with every close, which sets the day and week loss halts.
The account's own rules decide what fits: settled cash, position count, open risk, halts.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

import pandas as pd

from engine.account import Account
from engine.calendar import nyse
from engine.execution import Outcome, execute_steps
from engine.guards import Guard
from engine.prices import PriceHistory

EQUITY_COLUMNS = ["date", "backtest_equity_usd", "backtest_invested_usd", "open_positions"]


@dataclass
class PortfolioResult:
    outcomes: list[tuple[dict, Outcome]]  # (order, outcome), in entry order
    equity: pd.DataFrame  # one row per session, after the close
    account: Account


def run_portfolio(orders: list[dict], history: PriceHistory, guard: Guard, account: Account, *,
                  start: date | None = None, end: date | None = None,
                  break_before: int = 60, flag_after: int = 30) -> PortfolioResult:  # fmt: skip
    """Run every order; the equity curve covers start..end (default: first entry to last exit)
    and is extended if a position is still open at `end`."""
    cal = nyse()
    waiting: dict[date, list[dict]] = defaultdict(list)
    for o in orders:
        waiting[o["entry_session"]].append(o)
    if not waiting:
        first, last = start, end
    else:
        first = min([start, *waiting]) if start else min(waiting)
        last = max([end, *waiting]) if end else max(waiting)
    done: list[tuple[dict, Outcome]] = []
    curve: list[tuple] = []
    if first is None or last is None:
        return PortfolioResult(done, pd.DataFrame(curve, columns=EQUITY_COLUMNS), account)

    closes: dict[str, float] = {}
    live: list[list] = []  # [order, steps, next step]

    def advance(entry: list) -> bool:
        """Do the pending step; False once the order has finished."""
        try:
            entry[2] = next(entry[1])
            return True
        except StopIteration as stop:
            done.append((entry[0], stop.value))
            return False

    def run_phase(entries: list[list], day: date, phase: str) -> list[list]:
        kept = []
        for entry in entries:
            alive = True
            while alive and entry[2] == (day, phase):
                alive = advance(entry)
            if alive:
                kept.append(entry)
        return kept

    day = first if cal.is_session(first) else cal.next_session_after(first)
    while day <= last or live:
        closes.clear()
        live = run_phase(live, day, "open")
        fresh = []
        for o in _ranked(waiting.pop(day, [])):
            steps = execute_steps(o, history, account, guard, break_before=break_before,
                                  flag_after=flag_after,
                                  mark=lambda _, seen: closes.update(seen))  # fmt: skip
            entry = [o, steps, None]
            if advance(entry):
                fresh += run_phase([entry], day, "open")
        live = run_phase(live + fresh, day, "close")
        equity = account.mark(day, closes)
        invested = sum(p.shares * p.last_close for p in account.positions.values())
        curve.append((day, equity, invested, len(account.positions)))
        day = cal.offset(day, 1)
    done.sort(key=lambda x: (x[1].entry_session, x[1].event_id))
    return PortfolioResult(done, pd.DataFrame(curve, columns=EQUITY_COLUMNS), account)


def _number(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if math.isnan(x) else x


def _ranked(orders: list[dict]) -> list[dict]:
    """The rank_for_slots order (a test holds the two equal), without a DataFrame per session."""
    return sorted(orders, key=lambda o: (-_number(o.get("cluster_value_usd")),
                                         -_number(o.get("n_owners"))))  # fmt: skip
