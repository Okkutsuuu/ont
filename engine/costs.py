"""Trading costs: commission + half-spread + slippage, every component stated in the output.

Defaults: commission $0; half-spread h = max(0.05%, 0.5 x the Corwin-Schultz
estimate from the 20 sessions before entry) (CS 2012 is the full spread, so cs_factor = 0.5;
overnight adjustment on, negative two-day estimates set to 0, mean over the 19 pairs); slippage
0.10% per side (both floors are assumptions, 2x rerun via cost_multiplier). Buys pay ref *
(1 + hs + slip) + commission; sells receive ref * (1 - hs - slip) - commission. All amounts are
backtest values.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date

import numpy as np

from engine.prices import Series, split_factors

_K = 3.0 - 2.0 * math.sqrt(2.0)


@dataclass(frozen=True)
class CostModel:
    commission_per_order_usd: float = 0.0
    slippage_bps: float = 10.0
    half_spread_floor_bps: float = 5.0
    cs_factor: float = 0.5  # h = max(floor, 0.5 x CS full-spread estimate)
    cs_window_sessions: int = 20
    cost_multiplier: float = 1.0  # P&L costs only: 1 = base run, 2 = the 2x stress rerun
    sizing_cost_multiplier: float = 2.0  # sized at the 2x stress in EVERY run

    def __post_init__(self) -> None:  # no negative or non-finite cost input
        for name in ("commission_per_order_usd", "slippage_bps", "half_spread_floor_bps",
                     "cost_multiplier", "sizing_cost_multiplier"):  # fmt: skip
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"cost model: {name} must be finite and >= 0")

    def half_spread_bps(self, cs_spread: float) -> float:
        """max(floor, cs_factor * Corwin-Schultz spread), in bps; NaN if CS is unavailable."""
        if not np.isfinite(cs_spread):
            return float("nan")
        return max(self.half_spread_floor_bps, self.cs_factor * cs_spread * 1e4)

    def _sizing_cost(self, half_spread_bps: float) -> tuple[float, float]:
        """(round-trip cost fraction c, fixed $) of the sizing basis:
        c = 2 x m x (h + slippage) with m = sizing_cost_multiplier, h the entry-side half-spread
        for both sides, the exit costed on the full notional. Commissions (2 orders) are at the
        same m."""
        m = self.sizing_cost_multiplier
        c = 2.0 * m * (half_spread_bps + self.slippage_bps) * 1e-4
        return c, 2.0 * m * self.commission_per_order_usd  # ASSUMED: commission x m = 2 in sizing

    def round_trip_risk(
        self, notional: float, stop_distance: float, half_spread_bps: float
    ) -> float:
        """Modeled entry-to-stop loss including fees on the sizing basis:
        notional x (L + c) + commissions. Independent of the run's cost_multiplier, so the
        base and the 2x run hold the same positions; the account checks this same number."""
        c, fixed = self._sizing_cost(half_spread_bps)
        return notional * (stop_distance + c) + fixed

    def size_for_risk(self, max_loss: float, stop_distance: float, half_spread_bps: float) -> float:
        """Largest notional whose round_trip_risk is max_loss: (max_loss - fixed) / (L + c),
        i.e. $10 / (L + 4 x (h + 0.10%)) at the defaults (0 if fixed costs exceed it)."""
        c, fixed = self._sizing_cost(half_spread_bps)
        return max(0.0, (max_loss - fixed) / (stop_distance + c))

    def fill(self, side: str, ref_price: float, shares: float, half_spread_bps: float) -> Fill:
        if side not in ("buy", "sell"):
            raise ValueError(f"side must be buy or sell, got {side!r}")
        m = self.cost_multiplier
        gross = ref_price * shares
        hs = gross * half_spread_bps * 1e-4 * m
        slip = gross * self.slippage_bps * 1e-4 * m
        comm = self.commission_per_order_usd * m
        cash = -(gross + hs + slip + comm) if side == "buy" else gross - hs - slip - comm
        return Fill(side, ref_price, shares, gross, comm, hs, slip, cash,
                    half_spread_bps * m, self.slippage_bps * m)  # fmt: skip


@dataclass(frozen=True)
class Fill:
    side: str
    ref_price: float
    shares: float
    gross_usd: float
    commission_usd: float
    half_spread_usd: float
    slippage_usd: float
    cash_usd: float  # signed account cash flow: negative for a buy
    half_spread_bps: float
    slippage_bps: float

    @property
    def costs_usd(self) -> float:
        return self.commission_usd + self.half_spread_usd + self.slippage_usd

    def as_dict(self) -> dict:
        return asdict(self) | {"costs_usd": self.costs_usd}


def corwin_schultz(high, low, close, overnight_adjust: bool = True) -> float:
    """Corwin-Schultz (2012) bid-ask spread estimate (a fraction, full spread) from daily
    high/low over consecutive 2-day pairs: negative pair estimates set to 0, mean over pairs,
    overnight-return adjustment per the paper. NaN when no valid pair exists."""
    h = np.asarray(high, dtype=float)
    lo = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    h1, l1 = h[1:].copy(), lo[1:].copy()
    if overnight_adjust:
        prev_c = c[:-1]
        up = l1 > prev_c
        down = h1 < prev_c
        gap_up = np.where(up, l1 - prev_c, 0.0)
        gap_dn = np.where(down, prev_c - h1, 0.0)
        h1, l1 = h1 - gap_up + gap_dn, l1 - gap_up + gap_dn
    h0, l0 = h[:-1], lo[:-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.log(h0 / l0) ** 2 + np.log(h1 / l1) ** 2
        gamma = np.log(np.maximum(h0, h1) / np.minimum(l0, l1)) ** 2
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)
        s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    valid = np.isfinite(s) & (l0 > 0) & (l1 > 0)
    if not valid.any():
        return float("nan")
    return float(np.mean(np.maximum(s[valid], 0.0)))


def half_spread_at(costs: CostModel, s: Series, day: date, splits) -> float:
    """Half-spread (bps) for a fill on `day`, from the cs_window_sessions rows before it."""
    w = s.upto(day)
    n = costs.cs_window_sessions
    if len(w) < n:
        return math.nan
    d, h, lo, c = w.dates[-n:], w.high[-n:], w.low[-n:], w.close[-n:]
    f = split_factors(d, splits, d[-1].astype(object))
    return costs.half_spread_bps(corwin_schultz(h / f, lo / f, c / f))
