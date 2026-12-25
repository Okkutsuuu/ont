"""Execute one long order row on daily bars through the cash account.

Rules: the order fills at the entry session's open if that open is <= limit; the stop basis is that
open (before costs); the entry-day close is the first stop check; a close >= stop_pct below the
basis sells at the next open; otherwise the close of trading day hold_sessions after the entry day
is the last check and the sale is the next open. An order whose scheduled exit is after exit_cap is
excluded before any outcome price is read. execute() itself never reads a bar or corporate action
dated after guard.exit_cap, whatever the caller passes: a position still open at the cap session
with no valid open there is excluded_cap (counted, risk kept reserved, no sale, no money number).
Splits apply at the ex-date open, dividends are credited on the ex-date, a delisting closes the
position at last close x (1 + delist_return), or, when that is not finite, writes it off as
unpriced. A missing mid-hold or exit bar with later bars present is simulated and flagged on the
row: the stop check skips it, the exit is the next available open. A missing entry bar with later
bars present is class X-live: counted, no entry, no money number. A missing entry bar with no later
bar, or a series that ends before an exit open, is unpriced, never filled with a guess, except that
a position whose run of sessions with no valid open reaches the cap session and is at most 10
sessions long (the gap limit) is excluded_cap, not written off; a longer run is unpriced, and a row
with no valid open counts as an absent session. Both fills use the entry-side half-spread. The
data-break check that can make an event unpriced reads only the 60 sessions before entry; a break
after entry is a flag on the row (flag_after sessions) and the trade is simulated normally. All
money values are backtest values.

suspected_split: from the last close before entry through the exit open (the entry gap included),
an as-traded close-to-open ratio <= 0.80 or >= 1.25 is flagged. It is confirmed only on an exact
match in the optional split_facts input (_sec_confirmation); a corporate-actions split row never
confirms it. Confirmed = adjusted by the fact's factor and priced; otherwise the event is
unpriced_split and counted on the row.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np

from engine.account import Account
from engine.calendar import NYSECalendar, nyse
from engine.costs import Fill, half_spread_at
from engine.guards import Guard
from engine.prices import Actions, PriceHistory, Series, data_break

COUNTED = ("X-live", "excluded", "excluded_cap")  # counted on the row, audit and report
SPLIT_LOW, SPLIT_HIGH = 0.80, 1.25  # both bounds inclusive, fixed
GAP_LIMIT = 10  # a gap > 10 sessions is unpriced
REVERSE_SPLIT = 3.0  # in split-adjusted prices, an overnight tripling is a reverse split the
# provider missed far more often than a gain, so it stays without a result
UNPRICED_SPLIT = ("unpriced_split: suspected_split (overnight ratio <= 0.80 or >= 1.25) with no "
                  "exact SEC confirmation; not adjusted, not priced")  # fmt: skip


@dataclass
class Outcome:
    event_id: str
    symbol: str
    entry_session: date
    status: str = ""  # filled | unfilled | no_trade | unpriced | excluded | excluded_cap | X-live
    reason: str = ""
    entry_time: datetime | None = None
    entry_fill: Fill | None = None
    exit_session: date | None = None
    exit_time: datetime | None = None
    exit_reason: str = ""
    exit_fill: Fill | None = None
    exit_value_usd: float | None = None  # delisting cash-out (no trading costs)
    stop_checks: list[dict] = field(default_factory=list)
    dividends_usd: float = 0.0
    splits: list[dict] = field(default_factory=list)
    # a data break found AFTER entry: a flag only, set after the outcome is decided
    post_entry_data_break: bool = False
    post_entry_break_offset: int | None = None  # sessions after entry (0 = entry day)
    post_entry_break_reason: str = ""
    unresolved_locked_cash_usd: float | None = None  # entry cash locked by an unpriced exit
    # sessions after entry with no bar while later bars exist (stop check skipped,
    # or the exit moved to the next available open); a flag on the row, never a 0 or a guess
    missing_bar_sessions: list[date] = field(default_factory=list)
    suspected_splits: list[dict] = field(default_factory=list)

    @property
    def missing_bar_flag(self) -> bool:
        return bool(self.missing_bar_sessions)

    def pnl(self) -> dict:
        if self.entry_fill is None or (self.exit_fill is None and self.exit_value_usd is None):
            return {}
        e, x = self.entry_fill, self.exit_fill
        exit_gross = x.gross_usd if x else self.exit_value_usd
        exit_cash = x.cash_usd if x else self.exit_value_usd
        costs = e.costs_usd + (x.costs_usd if x else 0.0)
        net = e.cash_usd + exit_cash + self.dividends_usd
        return dict(gross_pnl_usd=exit_gross - e.gross_usd, costs_usd=costs,
                    dividends_usd=self.dividends_usd, net_pnl_usd=net,
                    net_return_on_notional=net / e.gross_usd)  # fmt: skip


def execute(order: dict, history: PriceHistory, account: Account, guard: Guard, **kw) -> Outcome:
    """Run one order on its own account, start to finish (keywords as in execute_steps)."""
    steps = execute_steps(order, history, account, guard, **kw)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


Step = tuple[date, str]  # (session, "open" | "close"): what the order does next, not yet done


def execute_steps(order: dict, history: PriceHistory, account: Account, guard: Guard, *,
                  break_before: int = 60, flag_after: int = 30, cal: NYSECalendar | None = None,
                  split_facts=None, mark: Callable[[date, dict[str, float]], object] | None = None,
                  ) -> Generator[Step, None, Outcome]:  # fmt: skip
    """The same event loop, paused before each session's open and close, so engine.portfolio can
    run many orders through one account in date order. `mark` replaces account.mark: a shared
    account must be marked once per session, after every position's close, or its day-loss halt
    would see one position at a time."""
    mark = mark or account.mark
    cal = cal or nyse()
    sym, e = str(order["symbol"]), order["entry_session"]
    out = Outcome(str(order["event_id"]), sym, e)
    audit = account.audit
    post_end: date | None = None  # set once the pre-entry eligibility check has passed

    def finish(status: str, reason: str) -> Outcome:
        out.status, out.reason = status, reason
        if post_end is not None:  # flag only: runs after the decision, never feeds it
            hit = data_break(s, e, post_end, cal, acts)
            if hit:
                out.post_entry_data_break, out.post_entry_break_reason = True, hit[0]
                out.post_entry_break_offset = len(cal.sessions_between(e, hit[1])) - 1
        audit.log("outcome", event_id=out.event_id, status=status, reason=reason,
                  post_entry_data_break=out.post_entry_data_break,
                  missing_bar_sessions=out.missing_bar_sessions,
                  counted={c: int(status == c) for c in COUNTED})  # fmt: skip
        return out

    if order["decision"] != "order":
        return finish(order["decision"], order["reason"])
    hold, stop_pct = int(order["hold_sessions"]), float(order["stop_pct"])
    sched_exit = cal.offset(e, hold + 1)
    if sched_exit > guard.exit_cap:
        return finish("excluded", "excluded: scheduled exit after exit_cap (counted)")
    yield e, "open"
    s, acts = _upto_cap(history.series(sym), history.actions(sym), guard.exit_cap)
    if s is None:
        return finish("unpriced", "unpriced: no price series for the symbol")
    if acts.delist and acts.delist[0] < e:
        return finish("unpriced", "unpriced: delisted before the entry session")
    # eligibility reads only data before the entry session (<= decision time)
    pre = data_break(s, cal.offset(e, -break_before), cal.offset(e, -1), cal, acts)
    if pre:
        return finish("unpriced", f"unpriced: {pre[0]} before entry")
    post_end = min(cal.offset(e, flag_after - 1), guard.exit_cap,
                   acts.delist[0] if acts.delist else guard.exit_cap)  # fmt: skip
    i = s.row(e)
    if i is None or not s.open[i] > 0:
        if s.dates[-1].astype(object) > e:  # later bars present -> class X-live
            return finish("X-live", "X-live: missing entry bar (no valid open on the entry "
                          "session), later bars present; no entry, no price")  # fmt: skip
        return finish("unpriced", "unpriced: no valid open on the entry session")
    px = float(s.open[i])
    out.entry_time = cal.open_at(e)

    gaps: list[date] = []  # suspected_split days so far: only what is known on each day
    tied: set[int] = set()  # facts that confirmed a gap: one fact adjusts at most one gap

    def suspected(day: date) -> str:  # "" (no flag), "confirmed" or "unconfirmed"
        ratio = _overnight_ratio(s, day, acts.splits)
        if ratio is None or SPLIT_LOW < ratio < SPLIT_HIGH:
            return ""
        if history.split_adjusted and ratio < REVERSE_SPLIT:
            return ""
        gaps.append(day)
        hit = _sec_confirmation(split_facts, order.get("issuer_cik"), day, guard.exit_cap, gaps,
                                tied)  # fmt: skip
        factor = None if hit is None else hit[1]
        if hit is not None:
            tied.add(hit[0])
        out.suspected_splits.append(dict(day=day, ratio=ratio, confirmed=factor is not None,
                                         factor=factor))  # fmt: skip
        audit.log("suspected_split", event_id=out.event_id, **out.suspected_splits[-1])
        if factor is not None and out.entry_fill is not None:  # own position only: a shared
            # account may already hold this symbol for another event
            account.apply_split(day, sym, factor)
            out.splits.append(dict(day=day, ratio=factor, source="SEC-confirmed suspected_split"))
        return "unconfirmed" if factor is None else "confirmed"

    entry_gap = suspected(e)
    if entry_gap == "unconfirmed":  # the entry gap is inside the window
        return finish("unpriced_split", UNPRICED_SPLIT)
    limit = float(order["limit_px"])
    # an SEC-confirmed entry split the corporate-actions file did not already put
    # into the limit (as insider_cluster divides the prior close by splits since the prior
    # session) moves the limit to the post-split share basis, once
    if entry_gap == "confirmed" and not any(cal.offset(e, -1) < ex <= e for ex, _ in acts.splits):
        limit /= out.suspected_splits[-1]["factor"]
        audit.log("entry_limit_split_adjusted", event_id=out.event_id, day=e,
                  factor=out.suspected_splits[-1]["factor"], limit_px=limit)  # fmt: skip
    if not (math.isfinite(limit) and limit > 0):  # a NaN limit never lets a fill through
        return finish("unpriced", "unpriced: no finite positive entry limit")
    if px > limit + 1e-9:
        return finish("unfilled", "unfilled: entry open above the limit (prior close + 2%)")
    # one entry-side estimate (the 20 sessions before entry) costs both fills
    hs = half_spread_at(account.costs, s, e, acts.splits)
    if math.isnan(hs):
        return finish("unpriced", "unpriced: no Corwin-Schultz spread estimate before entry")
    out.entry_fill = account.buy(day=e, symbol=sym, ref_price=px,
                                 notional_usd=float(order["notional_usd"]),
                                 risk_usd=float(order["risk_usd"]),
                                 stop_distance=float(order["L"]), stop_pct=stop_pct,
                                 M=order.get("M"),
                                 adv_usd=float(order.get("adv20_usd", math.nan)),
                                 half_spread_bps=hs, sector=order.get("sector"))  # fmt: skip
    if out.entry_fill is None:
        return finish("no_trade", audit.records[-1]["reason"])
    audit.log("entry", event_id=out.event_id, day=e, time=out.entry_time, ref_px=px)

    def excluded_cap(day: date) -> Outcome:
        audit.log("excluded_cap", event_id=out.event_id, day=day,
                  open_risk_usd=account.open_risk_usd,
                  open_positions=len(account.positions))  # fmt: skip
        return finish("excluded_cap", "excluded_cap: no valid open on the cap session, so the "
                      "exit would land after exit_cap; position and risk kept through exit_cap, "
                      "no sale (counted)")  # fmt: skip

    def unresolved(day: date, reason: str, status: str = "unpriced") -> Outcome:  # no guess
        account.write_off_unresolved(day, sym, reason)
        out.unresolved_locked_cash_usd = -out.entry_fill.cash_usd
        return finish(status, reason)

    def series_end(day: date, reason: str) -> Outcome:
        cap_day = cal.sessions_between(e, guard.exit_cap)[-1]  # last session <= exit_cap
        if 0 < _no_open_run(s, cap_day, cal) <= GAP_LIMIT:  # a gap through the cap, not an end
            return excluded_cap(cap_day)
        return unresolved(day, reason)

    exit_day, why = sched_exit, f"time: close of trading day {hold} after the entry day"
    for k in range(hold + 1):
        day = cal.offset(e, k)
        if k > 0:
            yield day, "open"
            flag = suspected(day)
            if flag == "unconfirmed":
                return unresolved(day, UNPRICED_SPLIT, "unpriced_split")
            _actions_on(day, out, account, acts, splits=not flag)
        yield day, "close"
        delisted = _delisted(day, out, account, s, acts, cal)
        if delisted is not None:
            return unresolved(day, delisted) if delisted else finish("filled", "")
        r = s.row(day)
        if r is None and s.dates[-1].astype(object) < day:
            return series_end(day, "unpriced: series ends inside the holding window "
                              "without a delist return")  # fmt: skip
        if r is None or not math.isfinite(s.close[r]):  # a NaN close is a missing bar (8b)
            out.missing_bar_sessions.append(day)
            audit.log("missing_bar", event_id=out.event_id, day=day, note="no stop check")
            continue
        close, basis = float(s.close[r]), account.positions[sym].entry_ref
        drawdown = 1.0 - close / basis
        hit = drawdown >= stop_pct - 1e-12
        out.stop_checks.append(dict(day=day, session=k, close=close, basis=basis,
                                    drawdown=drawdown, triggered=hit))  # fmt: skip
        audit.log("stop_check", event_id=out.event_id, **out.stop_checks[-1])
        mark(day, {sym: close})
        if hit:
            exit_day, why = cal.offset(day, 1), f"stop: close >= {stop_pct:.0%} below the fill"
            break
    day = exit_day  # no valid open here but later bars -> next available open
    while True:
        yield day, "open"
        flag = suspected(day)
        if flag == "unconfirmed":
            return unresolved(day, UNPRICED_SPLIT, "unpriced_split")
        _actions_on(day, out, account, acts, splits=not flag)
        delisted = _delisted(day, out, account, s, acts, cal, before_open=True)
        if delisted is not None:
            return unresolved(day, delisted) if delisted else finish("filled", "")
        r = s.row(day)
        if _has_open(s, r):  # an infinite open is no valid open: the account never sells at it
            break
        if cal.offset(day, 1) > guard.exit_cap:  # the next available open is after the cap:
            # the same rule for a run, so rows with no valid open count as absent ones
            return series_end(day, "unpriced: no valid open on or after the exit session")
        if s.dates[-1].astype(object) <= day:  # no later bar: written off
            return series_end(day, "unpriced: no valid open on or after the exit session")
        out.missing_bar_sessions.append(day)
        audit.log("missing_bar", event_id=out.event_id, day=day, note="no exit open")
        day = cal.offset(day, 1)
    if day != exit_day:
        why += "; sold at the next available open (exit-session bar missing)"
    out.exit_fill = account.sell(day=day, symbol=sym, ref_price=float(s.open[r]),
                                 half_spread_bps=hs, reason=why)  # fmt: skip
    out.exit_session, out.exit_time, out.exit_reason = day, cal.open_at(day), why
    mark(day, {})
    return finish("filled", "")


def _upto_cap(s: Series | None, acts: Actions, cap: date) -> tuple[Series | None, Actions]:
    """Only rows dated on or before exit_cap: nothing after the cap reaches any decision."""
    if s is not None:
        s = s.upto(cap + timedelta(days=1))
        s = s if len(s) else None
    return s, Actions(tuple(x for x in acts.splits if x[0] <= cap),
                      tuple(x for x in acts.dividends if x[0] <= cap),
                      acts.delist if acts.delist and acts.delist[0] <= cap else None)  # fmt: skip


def _has_open(s: Series, r: int | None) -> bool:
    """A bar with a valid open: finite and > 0."""
    return r is not None and math.isfinite(s.open[r]) and s.open[r] > 0


def _no_open_run(s: Series, cap_day: date, cal: NYSECalendar) -> int:
    """Sessions in the run with no valid open that ends on cap_day, counted back from it (the
    count stops at GAP_LIMIT + 1). s is already cut at the cap: nothing after it is read. A row
    with no valid open (NaN, 0 or infinite) counts the same as an absent session."""
    n, day = 0, cap_day
    while n <= GAP_LIMIT:
        if _has_open(s, s.row(day)):
            break
        n, day = n + 1, cal.offset(day, -1)
    return n


def _overnight_ratio(s: Series, day: date, splits=()) -> float | None:
    """As-traded open on `day` / the last finite close before it; None without a valid pair.
    That close is put on the current share basis first, divided by the corporate-actions
    splits with an ex-date after it and before `day` (already applied on a session with no
    bar), so one split is never adjusted twice. A split dated `day` itself is not in it: the
    as-traded ex-date gap stays a suspected_split."""
    r = s.row(day)
    if r is None or not s.open[r] > 0:
        return None
    ok = np.flatnonzero(np.isfinite(s.close[:r]) & (s.close[:r] > 0))
    if not ok.size:
        return None
    since = s.dates[ok[-1]].astype(object)
    applied = math.prod(x for ex, x in splits if since < ex < day)
    return float(s.open[r]) / (float(s.close[ok[-1]]) / applied)


def _sec_confirmation(facts, cik, day: date, cap: date, gaps=(),
                      tied=frozenset()) -> tuple[int, float] | None:  # fmt: skip
    """(index, factor) of an exact match, else None (fail closed): an SEC split
    fact {cik, factor, period_start, period_end, filed} for the same CIK, with an explicit
    numeric factor, whose period overlaps the move date, filed and ending on or before exit_cap.
    filed on or before the move date too; a fact filed later confirms nothing.
    one fact adjusts at most one gap. A fact already tied to a gap (`tied`), or
    whose period also covers another suspected gap known by `day` (`gaps`), confirms nothing.
    Point in time: a gap after `day` is not known yet and never changes this answer."""
    for k, f in enumerate(facts or ()):
        if k in tied:
            continue
        try:
            fcik, factor = f["cik"], f["factor"]
            start, end, filed = f["period_start"], f["period_end"], f["filed"]
        except (KeyError, TypeError):
            continue
        explicit = isinstance(factor, int | float) and not isinstance(factor, bool)
        if not (explicit and math.isfinite(factor) and factor > 0 and cik is not None):
            continue
        if str(fcik).strip() != str(cik).strip():
            continue
        if not all(isinstance(x, date) for x in (start, end, filed)):
            continue
        if not (start <= day <= end and filed <= day and filed <= cap and end <= cap):
            continue
        if any(g != day and start <= g <= end for g in gaps):
            continue
        return k, float(factor)
    return None


def _actions_on(day: date, out: Outcome, account: Account, acts: Actions,
                splits: bool = True) -> None:  # fmt: skip
    """splits=False on a suspected_split day: its own rule governs it, never this file's row."""
    for ex, ratio in acts.splits if splits else ():
        if ex == day:
            account.apply_split(day, out.symbol, ratio)
            out.splits.append(dict(day=day, ratio=ratio))
    for ex, amount in acts.dividends:
        if ex == day:
            out.dividends_usd += account.credit_dividend(day, out.symbol, amount)


def _delisted(day: date, out: Outcome, account: Account, s: Series, acts: Actions,
              cal: NYSECalendar, before_open: bool = False) -> str | None:  # fmt: skip
    """None if no delisting applies; "" if the position was closed at delist_return; else the
    unpriced reason when last close x (1 + delist_return) is not finite (nothing is
    booked, the caller writes the position off). delist_date is the last trading day: a
    delisting dated on `day` is applied after its close, so at an exit open (before_open) only
    a delisting dated before `day` applies."""
    if not acts.delist or acts.delist[0] > day or (before_open and acts.delist[0] == day):
        return None
    d, ret = acts.delist
    last = s.upto(cal.next_session_after(d))
    value = account.positions[out.symbol].shares * float(last.close[-1]) * (1.0 + ret)
    if not math.isfinite(value):
        return "unpriced: delisting with no finite last close x (1 + delist_return); not closed"
    out.exit_value_usd = value
    account.close_at_value(day=day, symbol=out.symbol, value_usd=out.exit_value_usd,
                           reason="delisted: closed at delist_return")  # fmt: skip
    out.exit_session, out.exit_time = day, cal.close_at(day)
    out.exit_reason = "delisted: last close x (1 + delist_return)"
    return ""
