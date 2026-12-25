"""Stock ideas an agent can test: plain entry rules over public data (research only).

An idea turns prices (and, for insider_buying, SEC Form 4 purchases) into signals. A price signal
exists only at its session's close and a filing signal only at its SEC acceptance time, so the
earliest simulated purchase is the next session's open. Every signal then goes through the same
filters, sizing, costs and stop rules as the engine's own hypotheses. The rule names and
their limits are data (IDEAS), so an agent picks from a list and never sends code.
"""

from __future__ import annotations

import bisect
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from engine.account import AccountConfig
from engine.calendar import ET, earliest_action_at, nyse
from engine.costs import CostModel
from engine.hypotheses import View
from engine.hypotheses.insider_cluster import InsiderCluster, InsiderClusterConfig
from engine.prices import PriceHistory, Series, split_factors

INSIDER_COLUMNS = ["symbol", "accepted_at", "accession", "owner", "role", "trade_date", "shares",
                   "price_usd", "value_usd"]  # fmt: skip
READING_COLUMNS = ["symbol", "observed_on", "known_at", "value"]  # one row: a public number
SERIES_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,59}")
WARMUP_SESSIONS = 250  # sizing needs a year of prices before the first purchase


class IdeaError(ValueError):
    """An idea or parameter outside the published list. The message is safe to show."""


@dataclass(frozen=True)
class Param:
    default: float
    low: float
    high: float
    what: str
    whole: bool = True

    def check(self, name: str, value) -> float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise IdeaError(f"{name} must be a number")
        if not (math.isfinite(value) and self.low <= value <= self.high):
            raise IdeaError(f"{name} must be between {self.low:g} and {self.high:g}")
        if self.whole and value != int(value):
            raise IdeaError(f"{name} must be a whole number")
        return int(value) if self.whole else float(value)


@dataclass(frozen=True)
class SeriesParam:
    """The name of a saved series of readings: the one setting that is not a number."""

    what: str
    default: None = None
    low: None = None
    high: None = None

    def check(self, name: str, value) -> str:
        if not isinstance(value, str) or not SERIES_NAME.fullmatch(value):
            raise IdeaError(f"{name} must be the name of a saved series (see list_series)")
        return value


@dataclass(frozen=True)
class Idea:
    summary: str
    params: dict[str, Param | SeriesParam]
    find: Callable[[Series, np.ndarray, dict], tuple[np.ndarray, np.ndarray]] | None
    needs: tuple[str, ...] = ("prices",)


EXIT_PARAMS = {
    "hold_days": Param(20, 1, 120, "trading days to hold before selling"),
    "stop_pct": Param(0.10, 0.10, 0.50, "sell after a close this far below the purchase", False),
}


def _mean(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).rolling(n).mean().to_numpy()  # NaN wherever the window has a gap


def _turns_true(cond: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Rows where cond becomes true, given that the row before could be judged and was false."""
    out = np.zeros(len(cond), dtype=bool)
    out[1:] = cond[1:] & ~cond[:-1] & known[1:] & known[:-1]
    return out


def _momentum(s: Series, close: np.ndarray, p: dict):
    n = p["lookback_days"]
    ret = np.full(len(close), np.nan)
    ret[n:] = close[n:] / close[:-n] - 1.0
    return _turns_true(ret >= p["min_return"], np.isfinite(ret)), ret


def _sma_cross(s: Series, close: np.ndarray, p: dict):
    if p["fast_days"] >= p["slow_days"]:
        raise IdeaError("fast_days must be smaller than slow_days")
    gap = _mean(close, p["fast_days"]) / _mean(close, p["slow_days"]) - 1.0
    return _turns_true(gap > 0, np.isfinite(gap)), gap


def _breakout(s: Series, close: np.ndarray, p: dict):
    n = p["lookback_days"]
    over = np.full(len(close), np.nan)
    if len(close) > n:
        top = np.lib.stride_tricks.sliding_window_view(close, n).max(axis=1)[:-1]
        over[n:] = close[n:] / top - 1.0
    return _turns_true(over > 0, np.isfinite(over)), over


def _dip(s: Series, close: np.ndarray, p: dict):
    drop = np.full(len(close), np.nan)
    n = p["drop_days"]
    drop[n:] = 1.0 - close[n:] / close[:-n]
    trend = _mean(close, p["trend_days"])
    known = np.isfinite(drop) & np.isfinite(trend)
    return _turns_true((drop >= p["min_drop"]) & (close > trend), known), drop


IDEAS: dict[str, Idea] = {
    "momentum": Idea(
        "Buy when a stock's return over the lookback rises above a threshold.",
        {"lookback_days": Param(126, 20, 252, "trading days in the return window"),
         "min_return": Param(0.20, 0.0, 2.0, "return needed, 0.20 = 20%", False)}, _momentum),
    "moving_average_cross": Idea(
        "Buy when the short moving average crosses above the long one.",
        {"fast_days": Param(50, 5, 100, "days in the short average"),
         "slow_days": Param(200, 20, 250, "days in the long average")}, _sma_cross),
    "breakout": Idea(
        "Buy when a stock closes above its highest close of the lookback.",
        {"lookback_days": Param(126, 20, 252, "trading days in the prior high")}, _breakout),
    "dip_in_uptrend": Idea(
        "Buy a sharp drop in a stock that is still above its long moving average.",
        {"drop_days": Param(5, 1, 20, "trading days over which the drop is measured"),
         "min_drop": Param(0.08, 0.02, 0.50, "drop needed, 0.08 = 8%", False),
         "trend_days": Param(200, 50, 250, "days in the long average")}, _dip),
    "insider_buying": Idea(
        "Buy after several company insiders report open-market purchases (SEC Form 4).",
        {"min_buyers": Param(2, 1, 10, "different insiders who bought"),
         "window_days": Param(30, 1, 120, "calendar days in which their filings must fall"),
         "min_value_usd": Param(100_000, 0, 1e9, "total dollars bought", False),
         "cooldown_days": Param(90, 0, 365, "calendar days before the same stock can signal again"),
         }, None, ("prices", "insider_buys")),
    "public_signal": Idea(
        "Buy when a public number about a stock (page views, short volume, a satellite measure, a "
        "reading made from a picture) moves unusually far from its own recent past.",
        {"series": SeriesParam("name of the series of readings"),
         "lookback": Param(12, 4, 104, "earlier readings that define what is normal"),
         "min_move": Param(2.0, 0.5, 10.0, "how unusual, in standard deviations", False),
         "direction": Param(1, -1, 1, "1: buy after an unusual rise, -1: after an unusual fall"),
         "yearly": Param(0, 0, 1, "1: compare each reading with the one a year earlier first, for "
                                  "numbers with seasons"),
         }, None, ("prices", "readings")),
    "earnings_move": Idea(
        "Buy after the market's first reaction to an earnings report was unusually strong.",
        {"series": SeriesParam("name of a series made with the source earnings_dates"),
         "min_move": Param(2.0, 0.5, 10.0, "size of the reaction, in usual daily moves", False),
         "direction": Param(1, -1, 1, "1: buy after a jump, -1: after a fall"),
         }, None, ("prices", "readings")),
    "drop_without_news": Idea(
        "Buy a sharp drop that no earnings report explains.",
        {"series": SeriesParam("name of a series made with the source earnings_dates"),
         "drop_days": Param(5, 1, 20, "trading days over which the drop is measured"),
         "min_drop": Param(0.10, 0.02, 0.50, "drop needed, 0.10 = 10%", False),
         }, None, ("prices", "readings")),
}  # fmt: skip
EARNINGS_IDEAS = ("earnings_move", "drop_without_news")
USUAL_DAYS = 60  # daily moves before a report that say what is usual
REPORT_EVERY = timedelta(days=130)  # no report for longer: the list has a gap, so no judgement


def describe() -> list[dict]:
    return [dict(idea=k, summary=v.summary, needs=list(v.needs), params={
        n: dict(default=p.default, low=p.low, high=p.high, meaning=p.what)
        for n, p in (v.params | EXIT_PARAMS).items()}) for k, v in IDEAS.items()]  # fmt: skip


def check_params(idea: str, params: dict | None) -> dict:
    """The full parameter set: defaults plus the given values, each inside its limits."""
    if idea not in IDEAS:
        raise IdeaError(f"unknown idea; choose one of {sorted(IDEAS)}")
    spec = IDEAS[idea].params | EXIT_PARAMS
    unknown = sorted(set(params or {}) - set(spec))
    if unknown:
        raise IdeaError(f"unknown parameters {unknown}; {idea} takes {sorted(spec)}")
    full = {n: p.check(n, (params or {}).get(n, p.default)) for n, p in spec.items()}
    if idea == "moving_average_cross" and full["fast_days"] >= full["slow_days"]:
        raise IdeaError("fast_days must be smaller than slow_days")
    if full.get("direction") == 0:
        raise IdeaError("direction must be 1 or -1")
    return full


def signals(idea: str, params: dict, history: PriceHistory, symbols: list[str],
            insider_buys: pd.DataFrame | None = None,
            readings: pd.DataFrame | None = None) -> list[dict]:  # fmt: skip
    """Every signal the rule gives, each with the moment it could first be known."""
    if idea == "public_signal":
        if readings is None:
            raise IdeaError("public_signal needs a series of readings; make one first")
        return _reading_signals(params, readings, symbols)
    if idea in EARNINGS_IDEAS:
        if readings is None:
            raise IdeaError(f"{idea} needs a series made with the source earnings_dates")
        return _earnings_signals(idea, params, history, readings, symbols)
    if IDEAS[idea].find is None:
        if insider_buys is None:
            raise IdeaError("this dataset has no SEC insider purchases; fetch them first")
        return _insider_signals(params, insider_buys, symbols)
    out, cal = [], nyse()
    for sym in symbols:
        s = history.series(sym)
        if s is None or not len(s):
            continue
        close = _one_basis(s, history)
        hit, strength = IDEAS[idea].find(s, close, params)
        for i in np.flatnonzero(hit):
            day = s.dates[i].astype(object)
            out.append(_signal(f"{idea}:{sym}:{day}", sym, cal.close_at(day), strength[i]))
    return out


def _one_basis(s: Series, history: PriceHistory) -> np.ndarray:
    """Closes on one share basis: rules use ratios only, so a later split changes no past signal."""
    return s.close / split_factors(s.dates, history.actions(s.symbol).splits, date.max)


def _signal(event_id: str, symbol: str, known_at: datetime, strength: float, owners=None) -> dict:
    # cluster_value_usd and n_owners are the engine's ranking fields when slots are short
    return dict(event_id=event_id, symbol=symbol, release_at=known_at,
                cluster_value_usd=float(strength), n_owners=owners)  # fmt: skip


def _buyers(seen: pd.DataFrame) -> tuple[float, int]:
    """(dollars, independent buyers). A fund and its manager often report the same shares, once
    alone ("7") and once together ("7+8"): owners who ever file together are one buyer."""
    groups: list[set[str]] = []
    for text in seen["owner"].unique():
        mine = set(str(text).split("+"))
        for g in [g for g in groups if g & mine]:
            groups.remove(g)
            mine |= g
        groups.append(mine)
    buyer = seen["owner"].map(
        lambda t: next(i for i, g in enumerate(groups) if str(t).split("+")[0] in g))  # fmt: skip
    once = seen.assign(buyer=buyer).drop_duplicates(
        ["buyer", "trade_date", "shares", "price_usd"])  # fmt: skip
    return float(once["value_usd"].sum()), len(groups)


def _insider_signals(p: dict, buys: pd.DataFrame, symbols: list[str]) -> list[dict]:
    out = []
    table = buys[buys["symbol"].isin(symbols)].sort_values(["accepted_at", "accession"])
    window, cooldown = timedelta(days=p["window_days"]), timedelta(days=p["cooldown_days"])
    for sym, g in table.groupby("symbol", sort=True):
        last = None
        for known_at in g["accepted_at"].drop_duplicates():
            seen = g[(g["accepted_at"] <= known_at) & (g["accepted_at"] > known_at - window)]
            total, owners = _buyers(seen)
            if owners < p["min_buyers"] or total < p["min_value_usd"]:
                continue
            if last is not None and known_at - last < cooldown:
                continue
            last = known_at
            stamp = known_at.tz_convert(ET).strftime("%Y-%m-%dT%H%M%S")
            out.append(_signal(f"insider_buying:{sym}:{stamp}", sym, known_at.to_pydatetime(),
                               total, owners))  # fmt: skip
    return out


def _reading_signals(p: dict, readings: pd.DataFrame, symbols: list[str]) -> list[dict]:
    """A reading is judged only against readings that were already public when it came out."""
    out = []
    table = readings[(readings["series"] == p["series"]) & readings["symbol"].isin(symbols)]
    for sym, g in table.groupby("symbol", sort=True):
        g = g.sort_values(["known_at", "observed_on"], kind="stable")
        # the first published value counts: a later revision was not known at the time
        g = g.drop_duplicates("observed_on")
        # a reading that arrives late, about a day older than one already public, is no news
        g = g[g["observed_on"] >= g["observed_on"].cummax()]
        value = g["value"].to_numpy(dtype=float)
        if p["yearly"]:
            value = _versus_last_year(pd.to_datetime(g["observed_on"]), value)
        past = pd.Series(value).shift(1).rolling(p["lookback"])
        spread = past.std().to_numpy()
        spread = np.where(spread > 1e-12, spread, np.nan)
        move = p["direction"] * (value - past.mean().to_numpy()) / spread
        # a history that came out in one go tells one thing: its newest value
        newest = ~g["known_at"].duplicated(keep="last").to_numpy()
        for i in np.flatnonzero(_turns_true(move >= p["min_move"], np.isfinite(move)) & newest):
            known_at = g["known_at"].iloc[i]
            stamp = known_at.tz_convert(ET).strftime("%Y-%m-%dT%H%M%S")
            out.append(_signal(f"public_signal:{p['series']}:{sym}:{stamp}", sym,
                               known_at.to_pydatetime(), move[i]))  # fmt: skip
    return out


def _earnings_signals(idea: str, p: dict, history: PriceHistory, readings: pd.DataFrame,
                      symbols: list[str]) -> list[dict]:  # fmt: skip
    table, cal, out = readings[readings["series"] == p["series"]], nyse(), []
    if (table["value"] != 1).any():
        raise IdeaError(f"{idea} needs a series made with the source earnings_dates")
    for sym in symbols:
        s = history.series(sym)
        reports = sorted(set(table.loc[table["symbol"] == sym, "known_at"]))
        if s is None or len(s) < 2 or not reports:
            continue
        close, days = _one_basis(s, history), [d.astype(object) for d in s.dates]
        closed = [cal.close_at(d) for d in days]
        if idea == "earnings_move":
            hits = _reactions(p, close, days, closed, reports)
        else:
            hits = _quiet_drops(p, close, closed, reports)
        out += [_signal(f"{idea}:{sym}:{days[i]}", sym, closed[i], x) for i, x in hits]
    return out


def _reactions(p: dict, close: np.ndarray, days: list[date], closed: list[datetime],
               reports: list[pd.Timestamp]) -> list[tuple[int, float]]:  # fmt: skip
    """The first close after each report, against the close before it. Known at that close."""
    move, out = np.full(len(close), np.nan), []
    move[1:] = close[1:] / close[:-1] - 1.0
    for i in sorted({bisect.bisect_right(closed, r) for r in reports}):
        if not USUAL_DAYS < i < len(close) or nyse().offset(days[i], -1) != days[i - 1]:
            continue  # too early, not traded yet, or a missing day hides which move it was
        usual = float(np.std(move[i - USUAL_DAYS : i], ddof=1))
        size = p["direction"] * move[i] / usual if usual > 1e-12 else np.nan
        if size >= p["min_move"]:
            out.append((i, float(size)))
    return out


def _quiet_drops(p: dict, close: np.ndarray, closed: list[datetime],
                 reports: list[pd.Timestamp]) -> list[tuple[int, float]]:  # fmt: skip
    drop, n, out = np.full(len(close), np.nan), p["drop_days"], []
    drop[n:] = 1.0 - close[n:] / close[:-n]
    for i in np.flatnonzero(_turns_true(drop >= p["min_drop"], np.isfinite(drop))):
        k = bisect.bisect_right(reports, closed[i])  # reports out by this close
        if k and i > n and closed[i] - REPORT_EVERY <= reports[k - 1] <= closed[i - n - 1]:
            out.append((int(i), float(drop[i])))
    return out


def _versus_last_year(days: pd.Series, value: np.ndarray) -> np.ndarray:
    """Change against the reading nearest to 364 days earlier (at most 17 days off it)."""
    d = days.to_numpy().astype("datetime64[D]").astype(int)
    out = np.full(len(value), np.nan)
    for i in range(len(value)):
        off = np.abs(d[:i] - (d[i] - 364))
        if len(off) and off.min() <= 17:
            out[i] = value[i] - value[int(off.argmin())]
    return out


@dataclass(frozen=True)
class Rules:
    """The house risk rules, scaled to the account: at most 1% of it lost per position (entry to
    stop, costs included), 5% open risk, 24% in one stock, five positions, no new entries after
    a 3% day or 6% week loss. The same rules for every idea and every user."""

    account_usd: float = 1000.0
    costs: CostModel = field(default_factory=CostModel)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.account_usd) and 100 <= self.account_usd <= 10_000_000):
            raise IdeaError("account_usd must be between 100 and 10,000,000")

    @property
    def scale(self) -> float:
        return self.account_usd / 1000.0

    def account(self) -> AccountConfig:
        c, k = AccountConfig(), self.scale
        return replace(c, starting_cash_usd=c.starting_cash_usd * k,
                       max_loss_per_trade_usd=c.max_loss_per_trade_usd * k,
                       max_open_risk_usd=c.max_open_risk_usd * k,
                       day_halt_usd=c.day_halt_usd * k,
                       week_halt_usd=c.week_halt_usd * k)  # fmt: skip

    def sizing(self, params: dict, **change) -> InsiderCluster:
        c, k = InsiderClusterConfig(), self.scale
        return InsiderCluster(replace(
            c, hold_days=params["hold_days"], stop_pct=params["stop_pct"],
            max_notional_usd=c.max_notional_usd * k, max_loss_usd=c.max_loss_usd * k,
            sizing_min_sessions=WARMUP_SESSIONS, **change))  # fmt: skip


_NO_ROWS = pd.DataFrame()  # order_for takes its one signal directly


def make_order(sig: dict, params: dict, history: PriceHistory, rules: Rules) -> dict:
    """Size one signal from what was known before its entry session opened."""
    opens = earliest_action_at(sig["release_at"])
    entry = opens.date()
    view = View(opens, entry, nyse().offset(entry, -1), _NO_ROWS, history, rules.costs)
    # a later split makes past prices look small: $50 then can read $2.50 now, so with adjusted
    # prices a price floor would use the future. The floor on dollars traded has no such problem.
    floor = dict(min_px=0.0) if history.split_adjusted else {}
    return rules.sizing(params, **floor).order_for(sig, view) | dict(
        known_at=sig["release_at"].isoformat(), params=params)  # fmt: skip
