"""Backtest performance numbers. Every value describes a simulation, never a real account.

None means "not enough data to say": no annualised figure is given for under a year of sessions,
and no evidence verdict for fewer than MIN_TRADES trades in MIN_MONTHS different entry months.
"""

from __future__ import annotations

import functools
import math
from datetime import date
from statistics import NormalDist

import numpy as np
import pandas as pd

from engine.calendar import nyse
from engine.prices import PriceHistory

YEAR_SESSIONS = 252
MIN_TRADES = 30
MIN_MONTHS = 12
MAX_LOST = 0.05  # share of opened trades that may lack a result


def performance(equity: pd.Series, starting: float) -> dict:
    """Total return, CAGR, Sharpe (risk-free 0) and maximum drawdown of a daily value curve
    that began at `starting` before its first session."""
    v = np.concatenate([[starting], equity.to_numpy(dtype=float)])
    if len(v) < 2:
        return dict(total_return=None, cagr=None, sharpe=None, max_drawdown=None)
    daily = v[1:] / v[:-1] - 1.0
    years = len(daily) / YEAR_SESSIONS
    sd = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    long_enough = years >= 1.0
    return dict(
        total_return=float(v[-1] / v[0] - 1.0),
        cagr=float((v[-1] / v[0]) ** (1 / years) - 1.0) if long_enough and v[-1] > 0 else None,
        sharpe=float(daily.mean() / sd * math.sqrt(YEAR_SESSIONS))
        if long_enough and sd > 1e-12 else None,
        max_drawdown=float((v / np.maximum.accumulate(v) - 1.0).min()),
    )  # fmt: skip


def trade_stats(trades: pd.DataFrame) -> dict:
    """Statistics of closed trades: columns net_pnl_usd, net_return, costs_usd, held_sessions."""
    n = len(trades)
    if n == 0:
        return dict(trades=0)
    pnl, ret = trades["net_pnl_usd"], trades["net_return"]
    won, lost = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    return dict(
        trades=n, win_rate=float((pnl > 0).mean()), net_pnl_usd=float(pnl.sum()),
        costs_usd=float(trades["costs_usd"].sum()), mean_net_return=float(ret.mean()),
        median_net_return=float(ret.median()), best_net_return=float(ret.max()),
        worst_net_return=float(ret.min()),
        profit_factor=float(won / lost) if lost > 0 else None,
        mean_held_sessions=float(trades["held_sessions"].mean()),
    )  # fmt: skip


def _t_upper(t: float, df: int) -> float:
    """P(T > t) for Student's t and t >= 0, from the continued fraction of the incomplete beta."""
    a, b, x = df / 2, 0.5, df / (df + t * t)
    if x >= 1.0:
        return 0.5
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log1p(-x))  # fmt: skip

    def fraction(a: float, b: float, x: float) -> float:  # Lentz's method
        c, d = 1.0, 1 / max(1 - (a + b) * x / (a + 1), 1e-300)
        out = d
        for m in range(1, 1000):
            for k in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                      -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):  # fmt: skip
                d, c = 1 / (1 + k * d), 1 + k / c
                out *= d * c
            if abs(d * c - 1) < 1e-13:
                break
        return out

    if x < (a + 1) / (a + b + 2):
        return front * fraction(a, b, x) / a / 2
    return (1 - front * fraction(b, a, 1 - x) / b) / 2


def t_quantile(tail: float, df: int) -> float:
    """The t with P(T > t) = tail, for a tail below one half."""
    low, high = 0.0, 1.0
    while _t_upper(high, df) > tail:
        high *= 2
    for _ in range(100):
        mid = (low + high) / 2
        low, high = (mid, high) if _t_upper(mid, df) > tail else (low, mid)
    return high


def evidence(returns: pd.Series, entries: pd.Series, trials: int, measure: str, *,
             hold_days: int = 20, **more) -> dict:  # fmt: skip
    """Is the mean trade return different from zero, allowing for luck?

    The error clusters trades by entry month, because trades opened together share the same market,
    and by several months when trades are held longer than one, because those overlap too.
    `more` goes to judge() with the rest."""
    n = len(returns)
    when, together = pd.to_datetime(entries), max(1, math.ceil(hold_days / 21))
    months = (when.dt.year * 12 + when.dt.month - 1) // together
    groups, error = int(months.nunique()), None
    if n and groups > 1:
        r = returns.to_numpy(dtype=float)
        sums = pd.Series(r - r.mean()).groupby(months.to_numpy()).sum().to_numpy()
        error = math.sqrt(float((sums**2).sum()) * groups / (groups - 1)) / n
    return judge(dict(measure=measure, trades=n, entry_months=groups, error=error,
                      mean=float(returns.mean()) if n else None, **more), trials)  # fmt: skip


def judge(proof: dict, trials: int) -> dict:
    """The verdict for a number of tries. Trying 20 ideas and keeping the best is not a 95% test
    any more, so the interval widens with every try (Bonferroni), for old results as well. It uses
    Student's t, because the error itself is only estimated, from one number per month."""
    trials = max(1, int(trials))
    out = {**proof, "configurations_tried": trials, "low": None, "high": None}
    n, groups, error = out["trades"], out["entry_months"], out.get("error")
    if error is None and proof.get("low") is not None:  # saved before the error was written down
        z = NormalDist().inv_cdf(1 - 0.05 / (2 * proof["configurations_tried"]))
        error = out["error"] = (proof["high"] - proof["low"]) / (2 * z)
    lost, better = out.get("trades_without_result", 0), out.get("mean_vs_benchmark")

    def verdict(name: str, meaning: str) -> dict:
        return out | dict(verdict=name, meaning=meaning)

    if n < MIN_TRADES or groups < MIN_MONTHS or error is None:
        return verdict("not_enough_data", (
            f"{n} trades in {groups} separate periods: too few to judge (needs {MIN_TRADES} trades "
            f"in {MIN_MONTHS} periods of a month, or longer for long holds). Treat this as "
            "unknown, not as promising."))  # fmt: skip
    reach = t_quantile(0.05 / (2 * trials), groups - 1) * error
    out |= dict(low=out["mean"] - reach, high=out["mean"] + reach)
    if out["high"] < 0:
        return verdict("negative_in_backtest", (
            "The average simulated trade lost by more than bad luck would explain."))  # fmt: skip
    if out["low"] <= 0:
        return verdict("no_reliable_edge", (
            "The average simulated trade cannot be told apart from luck."))  # fmt: skip
    if lost > MAX_LOST * (n + lost):  # they may hide the worst losses
        return verdict(
            "no_reliable_edge",
            (
                f"{lost} opened trades have no result, because their prices stop or jump in a way "
                "that cannot be read. They may hide losses, so the average does not count."
            ),
        )
    if better is not None and better <= 0:
        return verdict("no_reliable_edge", (
            "It picked better than chance among these stocks, but simply holding the benchmark did "
            "as well or better."))  # fmt: skip
    if out.get("seen_before"):
        return verdict("not_enough_data", (
            "It looks good, but the agent had read lessons learned from these same years. Only "
            "prices that come later can confirm it."))  # fmt: skip
    return verdict("positive_in_backtest", (
        "The average simulated trade beat zero by more than luck would explain in this data. It "
        "can still fail on new data."))  # fmt: skip


def buy_and_hold(history: PriceHistory, symbols: list[str], start: date, end: date,
                 cash_usd: float) -> pd.Series:  # fmt: skip
    """Value per session of equal dollars in each symbol, bought at its first open in the window,
    held to the end, no costs. Dividends and delisting proceeds stay in cash; a symbol that has
    no bar yet waits in cash; a missing bar keeps the last value."""
    days = nyse().sessions_between(start, end)
    index = pd.DatetimeIndex(pd.to_datetime(days))
    total = pd.Series(0.0, index=index)
    if not symbols:
        return total + cash_usd
    each = cash_usd / len(symbols)
    for sym in symbols:
        value = pd.Series(np.nan, index=index)
        s, acts = history.series(sym), history.actions(sym)
        use = np.zeros(0, dtype=int) if s is None else np.flatnonzero(
            (s.dates >= np.datetime64(start, "D")) & (s.dates <= np.datetime64(end, "D"))
            & np.isfinite(s.close) & (s.close > 0))  # fmt: skip
        use = use[_first_open(s, use) :] if len(use) else use
        if len(use):
            bought = s.dates[use[0]]
            dates = s.dates[use]
            shares = np.full(len(use), each / s.open[use[0]])
            for ex, ratio in acts.splits:
                if np.datetime64(ex, "D") > bought:
                    shares[dates >= np.datetime64(ex, "D")] *= ratio
            held = pd.Series(shares, index=pd.DatetimeIndex(dates))
            value.loc[held.index] = held.to_numpy() * s.close[use]
            if acts.delist and pd.Timestamp(acts.delist[0]) >= held.index[0]:
                gone = value.loc[: pd.Timestamp(acts.delist[0])].last_valid_index()
                value.loc[value.index > gone] = np.nan
                value.loc[gone] *= 1.0 + acts.delist[1]
            value = value.ffill()
            for ex, amount in acts.dividends:
                day = pd.Timestamp(ex)
                owned = held.loc[:day]
                if np.datetime64(ex, "D") > bought and len(owned) and not (
                        acts.delist and ex > acts.delist[0]):  # fmt: skip
                    value.loc[value.index >= day] += float(owned.iloc[-1]) * amount
        total += value.fillna(each)
    return total


def _first_open(s, rows: np.ndarray) -> int:
    ok = np.flatnonzero(np.isfinite(s.open[rows]) & (s.open[rows] > 0))
    return int(ok[0]) if len(ok) else len(rows)


def open_to_open_return(history: PriceHistory, symbol: str, entry: date, exit_: date,
                        ) -> float | None:  # fmt: skip
    """Holding `symbol` from the entry open to the exit open, splits and dividends included."""
    s, acts = history.series(symbol), history.actions(symbol)
    a, b = (None, None) if s is None else (s.row(entry), s.row(exit_))
    if a is None or b is None or not (s.open[a] > 0 and s.open[b] > 0):
        return None
    shares, cash = 1.0, 0.0
    steps = [(d, 0, r) for d, r in acts.splits] + [(d, 1, v) for d, v in acts.dividends]
    for d, kind, v in sorted(steps):
        if entry < d <= exit_:
            if kind == 0:
                shares *= v
            else:
                cash += shares * v
    ratio = float((shares * s.open[b] + cash) / s.open[a])
    return ratio - 1.0 if math.isfinite(ratio) else None


def average_return(history: PriceHistory, symbols: list[str]):
    """(entry, exit) -> the mean open-to-open return of all these stocks, None without prices."""

    @functools.cache
    def of(entry: date, exit_: date) -> float | None:
        got = [open_to_open_return(history, s, entry, exit_) for s in symbols]
        # an overnight-style tripling is a reverse split the provider missed, not a return
        got = [x for x in got if x is not None and x < 2]
        return sum(got) / len(got) if got else None

    return of
