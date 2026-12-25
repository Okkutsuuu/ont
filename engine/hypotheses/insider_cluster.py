"""insider_cluster: buy after several insiders bought, long only.

Reads a signal table; the cluster rule itself was applied when that table was built. Per event,
from rows dated before the entry session only: as-traded price floor and ADV floor, Form 4 price
cross-check, sizing:
    M = max(worst adverse open-to-next-open, worst adverse close-to-next-open move) over the
        last 756 split-adjusted sessions ending at the last close before entry (>= 250 or no
        trade); adverse = loss side floored at 0
    L = stop_pct + M;  notional = min($240, $10 / (L + 4 x (h + 0.10%))): all-in $10 sized at
    the 2x cost stress in every run, h = the entry-side half-spread for both sides,
    the exit costed on the full notional; the run's cost multiplier applies to P&L only
and the entry limit = prior close + 2%. The engine executor fills at the entry-session
open, uses the fill as the stop basis, checks every close from the entry day through trading
day hold_days, and sells at the next open after a stop close or after day hold_days.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine.calendar import ET
from engine.costs import half_spread_at
from engine.guards import Guard, check_release_parsed, check_signals
from engine.hypotheses import ORDER_COLUMNS, SignalTableError, View
from engine.observations import ambiguous_headers, read_table, to_utc
from engine.prices import Series, adv_usd, split_factors
from engine.universe import RULES

SIGNAL_REQUIRED = [
    "event_id", "issuer_cik", "symbol", "release_at_utc", "release_basis",
    "earliest_action_at", "cluster_value_usd", "cooldown_ok",
]  # fmt: skip
_BOOL = {"true": True, "false": False, "1": True, "0": False}


def bool_column(values: pd.Series, name: str) -> pd.Series:
    """True/False (or 1/0) only; any other value, blank included, refuses the table."""
    out = values.map(lambda v: bool(v) if isinstance(v, bool | np.bool_)
                     else _BOOL.get(str(v).strip().lower()))  # fmt: skip
    bad = int(out.isna().sum())
    if bad:
        raise SignalTableError(f"signal table: {bad} rows with a non-boolean {name}")
    return out.astype(bool)


A4_STATUS = ("VERIFIED", "UNVERIFIED")


def a4_status_column(df: pd.DataFrame, pass_col: str) -> pd.Series:
    """Optional a4_status: VERIFIED or UNVERIFIED, case and spaces ignored; any
    other value, blank included, refuses the table. UNVERIFIED means an assumed pass, so
    UNVERIFIED with a False pass column is refused. A label only: it never drops a
    row and never turns a False pass into True. Absent column -> "unstated", never VERIFIED."""
    if "a4_status" not in df.columns:
        return pd.Series("unstated", index=df.index)
    st = df["a4_status"].map(lambda v: "" if pd.isna(v) else str(v).strip().upper())
    bad = int((~st.isin(A4_STATUS)).sum())
    if bad:
        raise SignalTableError(f"signal table: {bad} rows with an unknown a4_status")
    contra = int(((st == "UNVERIFIED") & ~df[pass_col]).sum())
    if contra:
        raise SignalTableError(
            f"signal table: {contra} rows with a4_status UNVERIFIED and {pass_col} False "
            "(UNVERIFIED means an assumed pass); refused"
        )
    return st


def check_release_notes(df: pd.DataFrame) -> None:
    """A modeled release needs its provenance in release_basis_note (the rule used, plus
    the source path and sha256 of the filing date); the engine never parses it.
    A modeled row with no note column or a blank note refuses the table. Observed rows may
    leave it blank or absent."""
    modeled = df["release_basis"] == "modeled"
    if not modeled.any():
        return
    if "release_basis_note" not in df.columns:
        raise SignalTableError(f"signal table: {int(modeled.sum())} release_basis=modeled rows "
                               "and no release_basis_note column; refused")  # fmt: skip
    blank = df["release_basis_note"].map(lambda v: pd.isna(v) or not str(v).strip())
    n = int((modeled & blank).sum())
    if n:
        raise SignalTableError(f"signal table: {n} release_basis=modeled rows with a blank "
                               "release_basis_note; refused")  # fmt: skip


@dataclass(frozen=True)
class InsiderClusterConfig:
    hold_days: int = 20
    stop_pct: float = 0.10
    entry_limit_pct: float = 0.02
    max_notional_usd: float = 240.0
    max_loss_usd: float = 10.0
    sizing_lookback_sessions: int = 756
    sizing_min_sessions: int = 250
    min_px: float = 5.0
    min_adv_usd: float = 5e6
    adv_sessions: int = 20
    form4_ratio_min: float = 0.8
    form4_ratio_max: float = 1.25
    # the 60 sessions ending at the last close before entry decide eligibility
    break_sessions_before: int = 60
    flag_sessions_after: int = 30  # post-entry break window: a row FLAG only, never a decision
    a4_rule: str = "or"  # "or" primary, "soi_first" the sensitivity rule


def trailing_m(s: Series, splits, lookback: int, min_sessions: int) -> tuple[float, int, str]:
    """(M, sessions used, problem). `s` must already end before the entry session."""
    w = s if len(s) <= lookback else Series(s.symbol, *(a[-lookback:] for a in s._arrays()))
    n = len(w)
    if n < min_sessions:
        return math.nan, n, f"no_trade: {n} sessions of history before entry (< {min_sessions})"
    f = split_factors(w.dates, splits, w.dates[-1].astype(object))
    o, c = w.open / f, w.close / f
    if not (np.isfinite(o).all() and np.isfinite(c).all() and (o > 0).all() and (c > 0).all()):
        return math.nan, n, "unpriced: missing or non-positive open/close in the sizing window"
    moves = np.concatenate([o[1:] / o[:-1] - 1.0, o[1:] / c[:-1] - 1.0])
    return max(0.0, -float(moves.min())), n, ""


class InsiderCluster:
    name = "insider_cluster"
    release_source = "sec_form4"  # the availability_exclusions source of these releases
    required_inputs = ("signals (CSV)", "prices", "corporate_actions?")

    def __init__(self, cfg: InsiderClusterConfig | None = None):
        self.cfg = cfg or InsiderClusterConfig()

    def load_signals(self, data: bytes, name: str, guard: Guard) -> pd.DataFrame:
        ambiguous = ambiguous_headers(data, name)  # before any row is read
        if ambiguous:
            raise SignalTableError(f"signal table: {len(ambiguous)} duplicate or ambiguous "
                                   f"column headers {ambiguous}; refused")  # fmt: skip
        df = read_table(data, name)
        missing = [c for c in SIGNAL_REQUIRED if c not in df.columns]
        if missing:
            raise SignalTableError(f"signal table: missing columns {missing}")
        rule = self.cfg.a4_rule
        if rule not in RULES:
            raise ValueError(f"unknown A4 rule {rule!r}; known: {list(RULES)}")
        if f"a4_pass_{rule}" not in df.columns:  # fail closed: no pass-through
            raise SignalTableError(f"signal table: missing column a4_pass_{rule} (US common stock, "
                             f"US common stock, rule {rule!r}); refused")  # fmt: skip
        df = df.copy()
        df["cooldown_ok"] = bool_column(df["cooldown_ok"], "cooldown_ok")
        for col in (f"a4_pass_{r}" for r in RULES if f"a4_pass_{r}" in df.columns):
            df[col] = bool_column(df[col], col)
        df["a4_status"] = a4_status_column(df, f"a4_pass_{rule}")
        check_release_notes(df)
        df["release_at"] = to_utc(df["release_at_utc"])
        check_release_parsed(df["release_at_utc"], df["release_at"])  # blank or valid
        # every row, timed or not, before any unknown-time drop: an untimed row
        # labelled holdout, or released after the dev cut, refuses the table
        check_signals(df["release_at"], guard, df["window"] if "window" in df.columns else None,
                      timed=df["release_basis"] != "unknown")  # fmt: skip
        dup = int(df["event_id"].duplicated().sum())
        if dup:
            raise SignalTableError(f"signal table: {dup} duplicate event_id rows")
        return df

    def filter_signals(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Signal-definition filters, before any order, with counts. One signal
        per issuer per 90 days, so a cooldown_ok=False row is not a signal. US common stock: a
        row whose a4_pass_<rule> is False is not US common stock under the selected rule (the
        per-transaction filter ran before the cluster tests when the table was built)."""
        cool, a4 = df["cooldown_ok"], df[f"a4_pass_{self.cfg.a4_rule}"]
        kept = df[cool & a4]
        counts = dict(signals_in=len(df), cooldown_dropped=int((~cool).sum()),
                      a4_rule=self.cfg.a4_rule, a4_dropped=int((cool & ~a4).sum()),
                      a4_unverified_rows=int((df["a4_status"] == "UNVERIFIED").sum()),
                      a4_unverified_kept=int((kept["a4_status"] == "UNVERIFIED").sum()),
                      )  # fmt: skip
        cols = {r: f"a4_pass_{r}" for r in RULES if f"a4_pass_{r}" in df.columns}
        for r, col in cols.items():  # signals before (signals_in) and after A4, per rule
            counts[f"a4_signals_after_{r}"] = int(df[col].sum())
        if len(cols) == len(RULES):  # signals that differ between the rules, by year
            differ = df[cols["or"]] != df[cols["soi_first"]]
            year = df["release_at"].dt.tz_convert(ET).dt.year.astype("Int64").astype(str)
            by_year = differ.groupby(year).sum()
            counts["a4_rules_differ_by_year"] = {y: int(n) for y, n in by_year.items() if n}
        return kept, counts | dict(signals_out=len(kept))

    def signals(self, view: View) -> pd.DataFrame:
        """One order row per visible signal, in table order (no ranking: a replay picks its
        row by event_id; rank_for_slots orders competitors for free slots)."""
        rows = [self.order_for(sig, view) for sig in view.signals.to_dict("records")]
        if not rows:
            return pd.DataFrame(columns=ORDER_COLUMNS)
        return pd.DataFrame(rows, columns=list(dict.fromkeys(ORDER_COLUMNS + list(rows[0]))))

    def order_for(self, sig: dict, view: View) -> dict:
        """Filter and size one signal from rows dated before the entry session only."""
        c = self.cfg
        row = dict(event_id=sig["event_id"], issuer_cik=sig.get("issuer_cik"),
                   symbol=str(sig["symbol"]), side="long",
                   entry_session=view.entry_session, stop_pct=c.stop_pct,
                   hold_sessions=c.hold_days, cluster_value_usd=sig["cluster_value_usd"],
                   n_owners=sig.get("n_owners"), sector=sig.get("sector"),
                   notional_usd=math.nan, risk_usd=math.nan,
                   limit_px=math.nan)  # fmt: skip

        def done(decision: str, reason: str, **kw) -> dict:
            return row | kw | {"decision": decision, "reason": reason}

        s = view.prices(row["symbol"])
        if s is None or len(s) == 0:
            return done("unpriced", "unpriced: no price rows before the entry session")
        if s.dates[-1].astype(object) != view.prev_session:
            return done("unpriced", "unpriced: no price row on the session before entry")
        prev = float(s.close[-1])
        splits = view.splits(row["symbol"])
        m, n, problem = trailing_m(s, splits, c.sizing_lookback_sessions, c.sizing_min_sessions)
        adv = adv_usd(s, c.adv_sessions)
        f4 = pd.to_numeric(pd.Series([sig.get("median_form4_price")]), errors="coerce").iloc[0]
        ratio = float(f4) / prev if pd.notna(f4) and prev > 0 else math.nan
        row |= dict(prev_close_as_traded=prev, adv20_usd=adv, sizing_sessions=n, M=m,
                    form4_price_ratio=ratio)  # fmt: skip
        if problem:
            return done(problem.split(":")[0], problem)
        if not prev >= c.min_px:
            return done("no_trade", f"no_trade: as-traded close before entry below ${c.min_px:g}")
        if not adv >= c.min_adv_usd:
            return done("no_trade", "no_trade: 20-session median dollar volume below the floor")
        if math.isfinite(ratio) and not c.form4_ratio_min <= ratio <= c.form4_ratio_max:
            return done("no_trade", "no_trade: Form 4 price / as-traded close outside 0.8-1.25")
        hs = half_spread_at(view.costs, s, view.entry_session, splits)
        if math.isnan(hs):
            return done("unpriced", "unpriced: no Corwin-Schultz spread estimate before entry")
        L = c.stop_pct + m
        # fees inside the risk limit: solve risk incl. round-trip costs = max loss
        notional = min(c.max_notional_usd, view.costs.size_for_risk(c.max_loss_usd, L, hs))
        if not notional > 0:
            return done("no_trade", "no_trade: fixed costs exceed the per-idea risk budget")
        risk = view.costs.round_trip_risk(notional, L, hs)
        split_now = math.prod(r for d, r in splits if d > view.prev_session)
        limit = prev / split_now * (1 + c.entry_limit_pct)
        return done("order", "", L=L, notional_usd=notional, risk_usd=risk, limit_px=limit,
                    sizing_half_spread_bps=hs)  # fmt: skip


RANK_TIE_RULE = "rank-tie rule: table order (ASSUMED), mechanics only, feeds no verdict"


def rank_for_slots(orders: pd.DataFrame) -> pd.DataFrame:
    """Only when more signals than free slots compete: larger total $ bought, then
    more insiders. Ties keep table order (stable sort).
    That tie rule is a choice, tagged in the output (RANK_TIE_RULE), and feeds no verdict."""
    value = pd.to_numeric(orders["cluster_value_usd"], errors="coerce").fillna(0)
    owners = pd.to_numeric(orders["n_owners"], errors="coerce").fillna(0)
    rank = orders.assign(_v=-value, _n=-owners).reset_index(drop=True)
    return orders.iloc[rank.sort_values(["_v", "_n"], kind="stable").index]  # by position


def earliest_from_table(value) -> pd.Timestamp | None:
    """The earliest_action_at column as an aware ET time (naive values read as ET)."""
    t = pd.to_datetime(value, errors="coerce")
    if pd.isna(t):
        return None
    return t.tz_localize(ET) if t.tzinfo is None else t.tz_convert(ET)
