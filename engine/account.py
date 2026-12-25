"""$1,000 cash account: long only, no leverage, T+1 settlement, risk caps and loss halts.

Buys are paid from settled cash only. A buy that would need unsettled sale proceeds is blocked
and logged as a good-faith violation, so no position is ever bought with unsettled funds and
no sale can be a good-faith violation. Every rejected action goes to the audit log.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from engine.audit import Audit
from engine.calendar import NYSECalendar, nyse
from engine.costs import CostModel, Fill

EPS = 1e-9
# the stop is a close >= 10% below the entry fill, so L = stop_pct + M >= 0.10.
# The floor on L is the order's own stop_pct; this only rejects a stop_pct below 10%
MIN_STOP_PCT = 0.10
M_LABEL = "M caller-supplied"


def _price_problem(ref_price: float, half_spread_bps: float) -> str:
    """A fill needs a finite price > 0 and a finite half-spread >= 0 ("" = fine)."""
    if not (math.isfinite(ref_price) and ref_price > 0):
        return "invalid_ref_price: not finite and > 0"
    if not (math.isfinite(half_spread_bps) and half_spread_bps >= 0):
        return "invalid_half_spread: not finite and >= 0"
    return ""


@dataclass(frozen=True)
class AccountConfig:
    account_type: str = "cash"
    starting_cash_usd: float = 1000.0
    max_loss_per_trade_usd: float = 10.0
    max_open_risk_usd: float = 50.0
    max_positions: int = 5
    max_per_sector: int = 2
    day_halt_usd: float = 30.0  # fixed dollars, not % of equity
    week_halt_usd: float = 60.0
    settlement_sessions: int = 1
    adv_cap_pct: float = 0.01
    fractional_default: bool = True
    whole_share_symbols: frozenset[str] = frozenset()

    def fractional(self, symbol: str) -> bool:
        return self.fractional_default and symbol not in self.whole_share_symbols


@dataclass
class Position:
    symbol: str
    shares: float
    entry_day: date
    entry_ref: float  # entry fill per share (stop basis), in current share units
    risk_usd: float
    sector: str | None
    last_close: float


class Account:
    def __init__(self, cfg: AccountConfig | None = None, costs: CostModel | None = None,
                 audit: Audit | None = None, cal: NYSECalendar | None = None):  # fmt: skip
        cfg = cfg or AccountConfig()
        if cfg.account_type == "margin":
            raise NotImplementedError("margin accounts are not implemented; cash account only")
        if cfg.account_type != "cash":
            raise ValueError(f"unknown account_type {cfg.account_type!r}")
        self.cfg, self.costs = cfg, costs or CostModel()
        self.audit = audit if audit is not None else Audit()
        self.cal = cal or nyse()
        self.settled_usd = cfg.starting_cash_usd
        self.pending: list[tuple[date, float]] = []  # (settlement session, amount)
        self.positions: dict[str, Position] = {}
        self.unresolved_usd = 0.0  # written-off positions, held in equity at their last mark
        self.blocked: set[date] = set()  # sessions with new entries halted
        self.last_equity = self.week_start_equity = cfg.starting_cash_usd
        self.last_mark_day: date | None = None

    @property
    def unsettled_usd(self) -> float:
        return sum(a for _, a in self.pending)

    @property
    def open_risk_usd(self) -> float:
        return sum(p.risk_usd for p in self.positions.values())

    def settle(self, day: date) -> None:
        due = sum(a for d, a in self.pending if d <= day)
        if any(d <= day for d, _ in self.pending):
            self.pending = [(d, a) for d, a in self.pending if d > day]
            self.settled_usd += due
            self.audit.log("settled", day=day, amount_usd=due)

    def _reject(self, action: str, reason: str, **kw) -> None:
        self.audit.reject(action, reason, **kw)
        return None

    def buy(self, *, day: date, symbol: str, ref_price: float, notional_usd: float,
            risk_usd: float, stop_distance: float, adv_usd: float, half_spread_bps: float,
            stop_pct: float | None = None, M: float | None = None, sector: str | None = None,
            side: str = "long") -> Fill | None:  # fmt: skip
        """risk_usd is the caller's entry-to-stop loss incl. modeled costs. The account
        recomputes it from notional, stop distance and costs and rejects a lower claim.
        stop_distance (L) is not trusted either: the account recomputes L = stop_pct + M and
        rejects any other value, a stop_pct below MIN_STOP_PCT, and a missing, NaN or negative
        M (fail closed). M itself is caller-supplied (M_LABEL): a limit for this replay."""
        c, kw = self.cfg, dict(day=day, symbol=symbol, notional_usd=notional_usd)
        if side != "long":
            return self._reject("buy", "no_shorting: short requests are rejected", **kw)
        if problem := _price_problem(ref_price, half_spread_bps):
            return self._reject("buy", problem, ref_price=ref_price,
                                half_spread_bps=half_spread_bps, **kw)  # fmt: skip
        self.settle(day)
        if day in self.blocked:
            return self._reject("buy", "halt: entries blocked after a day/week loss limit", **kw)
        if symbol in self.positions:
            return self._reject("buy", "already_open: one position per issuer", **kw)
        if len(self.positions) >= c.max_positions:
            return self._reject("buy", "max_positions", **kw)
        if sector is not None:
            if sum(p.sector == sector for p in self.positions.values()) >= c.max_per_sector:
                return self._reject("buy", "sector_cap", sector=sector, **kw)
        if M is None or not math.isfinite(M) or M < 0:
            return self._reject("buy", "invalid_M: missing, NaN or negative", M=M, **kw)
        if stop_pct is None or not math.isfinite(stop_pct) or stop_pct < MIN_STOP_PCT - EPS:
            return self._reject("buy", "invalid_stop_pct", stop_pct=stop_pct, **kw)
        if not math.isfinite(stop_distance) or stop_distance < stop_pct - EPS:
            return self._reject("buy", "invalid_stop_distance", stop_distance=stop_distance, **kw)
        if abs(stop_distance - (stop_pct + M)) > EPS:
            return self._reject("buy", "stop_distance_mismatch: L != stop_pct + M", M=M,
                                stop_distance=stop_distance, stop_pct=stop_pct, **kw)  # fmt: skip
        own = self.costs.round_trip_risk(notional_usd, stop_distance, half_spread_bps)
        if not risk_usd >= own - EPS:
            return self._reject("buy", "risk_understated: caller risk below the account's own",
                                risk_usd=risk_usd, account_risk_usd=own, **kw)  # fmt: skip
        if risk_usd > c.max_loss_per_trade_usd + EPS:
            return self._reject("buy", "max_loss_per_trade", risk_usd=risk_usd, **kw)
        if self.open_risk_usd + risk_usd > c.max_open_risk_usd + EPS:
            return self._reject("buy", "open_risk_cap", open_risk_usd=self.open_risk_usd, **kw)
        if not notional_usd > 0:
            return self._reject("buy", "zero_notional", **kw)
        if not (adv_usd > 0) or notional_usd > c.adv_cap_pct * adv_usd + EPS:
            return self._reject("buy", "liquidity_cap", adv_usd=adv_usd, cap_pct=c.adv_cap_pct,
                                **kw)  # fmt: skip
        shares = notional_usd / ref_price
        if not c.fractional(symbol):
            shares = math.floor(shares + EPS)
            if shares == 0:
                return self._reject("buy", "whole_share_rounding: zero shares", **kw)
        fill = self.costs.fill("buy", ref_price, shares, half_spread_bps)
        need = -fill.cash_usd
        if need > self.settled_usd + EPS:
            gfv = need <= self.settled_usd + self.unsettled_usd + EPS
            reason = ("good_faith_violation_blocked: buy would use unsettled proceeds" if gfv
                      else "insufficient_settled_cash")  # fmt: skip
            return self._reject("buy", reason, need_usd=need, settled_usd=self.settled_usd,
                                unsettled_usd=self.unsettled_usd, **kw)  # fmt: skip
        self.settled_usd -= need
        risk = max(
            risk_usd * fill.gross_usd / notional_usd,  # whole-share rounding lowers it
            self.costs.round_trip_risk(fill.gross_usd, stop_distance, half_spread_bps),
        )
        self.positions[symbol] = Position(symbol, shares, day, ref_price, risk, sector, ref_price)
        self.audit.log("fill", day=day, symbol=symbol, risk_usd=risk, L=stop_distance,
                       stop_pct=stop_pct, M=M, M_source=M_LABEL, **fill.as_dict())  # fmt: skip
        return fill

    def sell(self, *, day: date, symbol: str, ref_price: float, half_spread_bps: float,
             reason: str) -> Fill | None:  # fmt: skip
        pos = self.positions.get(symbol)
        if pos is None:
            return self._reject("sell", "no_shorting: sell without an open position",
                                day=day, symbol=symbol)  # fmt: skip
        if problem := _price_problem(ref_price, half_spread_bps):
            return self._reject("sell", problem, day=day, symbol=symbol, ref_price=ref_price,
                                half_spread_bps=half_spread_bps)  # fmt: skip
        self.settle(day)
        fill = self.costs.fill("sell", ref_price, pos.shares, half_spread_bps)
        self._close(day, pos, fill.cash_usd)
        self.audit.log("fill", day=day, symbol=symbol, exit_reason=reason, **fill.as_dict())
        return fill

    def close_at_value(self, *, day: date, symbol: str, value_usd: float, reason: str) -> None:
        """Close without a market sale (delisting cash-out at delist_return): no trading costs."""
        pos = self.positions[symbol]
        self._close(day, pos, value_usd)
        self.audit.log("closed_at_value", day=day, symbol=symbol, value_usd=value_usd,
                       shares=pos.shares, exit_reason=reason)  # fmt: skip

    def write_off_unresolved(self, day: date, symbol: str, reason: str) -> None:
        """An exit that cannot be priced: the position leaves the book and open risk with no
        guessed exit price. Its cash stays locked (never returned to settled cash); equity keeps
        it at the last mark so the write-off itself books no P&L."""
        pos = self.positions.pop(symbol)
        self.unresolved_usd += pos.shares * pos.last_close
        self.audit.log("unresolved", day=day, symbol=symbol, shares=pos.shares,
                       last_close=pos.last_close, reason=reason)  # fmt: skip

    def _close(self, day: date, pos: Position, cash_usd: float) -> None:
        del self.positions[pos.symbol]
        settle_day = self.cal.offset(day, self.cfg.settlement_sessions)
        self.pending.append((settle_day, cash_usd))

    def apply_split(self, day: date, symbol: str, ratio: float) -> None:
        pos = self.positions[symbol]
        pos.shares *= ratio
        pos.entry_ref /= ratio
        pos.last_close /= ratio
        self.audit.log("split", day=day, symbol=symbol, ratio=ratio, shares=pos.shares)

    def credit_dividend(self, day: date, symbol: str, per_share_usd: float) -> float:
        amount = self.positions[symbol].shares * per_share_usd
        self.settled_usd += amount
        self.audit.log("dividend", day=day, symbol=symbol, per_share_usd=per_share_usd,
                       amount_usd=amount)  # fmt: skip
        return amount

    def mark(self, day: date, closes: dict[str, float]) -> float:
        """Mark to the close. A day loss >= day_halt_usd blocks entries at the next session; a
        week-to-date loss >= week_halt_usd blocks entries for the rest of that ISO week."""
        self.settle(day)
        for sym, pos in self.positions.items():
            pos.last_close = closes.get(sym, pos.last_close)
        equity = (
            self.settled_usd
            + self.unsettled_usd
            + self.unresolved_usd
            + sum(p.shares * p.last_close for p in self.positions.values())
        )
        week = day.isocalendar()[:2]
        if self.last_mark_day is not None and self.last_mark_day.isocalendar()[:2] != week:
            self.week_start_equity = self.last_equity
        nxt = self.cal.offset(day, 1)
        day_pnl, week_pnl = equity - self.last_equity, equity - self.week_start_equity
        if day_pnl <= -self.cfg.day_halt_usd + EPS:
            self.blocked.add(nxt)
            self.audit.log("halt", scope="day", day=day, pnl_usd=day_pnl, blocks=nxt)
        if week_pnl <= -self.cfg.week_halt_usd + EPS:
            s = nxt
            while s.isocalendar()[:2] == week:
                self.blocked.add(s)
                s = self.cal.offset(s, 1)
            self.audit.log("halt", scope="week", day=day, pnl_usd=week_pnl)
        self.last_equity, self.last_mark_day = equity, day
        return equity
