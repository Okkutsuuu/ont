"""Test one idea on one dataset: walk-forward, costs, benchmark, and how sure the answer is.

    test_idea(...) -> Study       everything an agent or the dashboard shows
    screen(...)    -> list        stocks that match the idea on the newest bar

Simulation on past data only. No orders, no broker, no advice.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date

import pandas as pd

from engine.account import Account
from engine.audit import Audit
from engine.calendar import nyse
from engine.execution import Outcome
from engine.guards import Guard
from engine.ideas import WARMUP_SESSIONS, IdeaError, Rules, check_params, make_order, signals
from engine.metrics import (
    average_return,
    buy_and_hold,
    evidence,
    open_to_open_return,
    performance,
    trade_stats,
)
from engine.portfolio import run_portfolio
from engine.prices import PriceHistory
from engine.walkforward import Fold, Plan, choose, expand, folds, in_test

DISCLAIMER = (
    "Research on public data, not financial advice. Nobody here is a financial advisor and nothing "
    "here is a recommendation to buy or sell. Results are simulated; past results do not predict "
    "future ones. You can lose money. Any decision is yours and at your own risk."
)
CAVEATS = (
    "Stocks picked today for a test of the past are survivors: failed companies are missing, which "
    "makes results look better than they were.",
    "Daily bars only. Fills are assumed at the open plus a modeled spread and slippage; a real "
    "order can fill worse.",
    "Taxes are not included.",
)


@dataclass
class Study:
    summary: dict
    trades: pd.DataFrame  # one row per test-window signal, traded or not
    equity: pd.DataFrame
    folds: pd.DataFrame
    audit: Audit


def span(history: PriceHistory, symbols: list[str]) -> tuple[date, date]:
    """(first session with enough prior prices in at least one symbol, newest bar)."""
    firsts, lasts = [], []
    for sym in symbols:
        s = history.series(sym)
        if s is not None and len(s):
            lasts.append(s.dates[-1].astype(object))
            if len(s) > WARMUP_SESSIONS:
                firsts.append(s.dates[WARMUP_SESSIONS].astype(object))
    if not firsts:
        raise IdeaError(f"no symbol has more than {WARMUP_SESSIONS} sessions of prices")
    return min(firsts), max(lasts)


def _trade_row(order: dict, out: Outcome, history: PriceHistory, benchmark: str | None,
               average=None) -> dict:  # fmt: skip
    p, e = out.pnl(), out.entry_fill
    bench = open_to_open_return(history, benchmark, out.entry_session, out.exit_session) \
        if p and benchmark else None  # fmt: skip
    net = p.get("net_return_on_notional")
    others = average(out.entry_session, out.exit_session) if p and average else None
    return dict(
        label="backtest", event_id=out.event_id, symbol=out.symbol, fold=order["fold"],
        known_at=order["known_at"], status=out.status, reason=out.reason,
        entry_session=out.entry_session.isoformat(),
        exit_session=out.exit_session.isoformat() if out.exit_session else None,
        exit_reason=out.exit_reason,
        held_sessions=len(nyse().sessions_between(out.entry_session, out.exit_session)) - 1
        if p else None,
        entry_px_usd=e.ref_price if e else None,
        exit_px_usd=out.exit_fill.ref_price if out.exit_fill else None,
        shares=e.shares if e else None, notional_usd=e.gross_usd if e else None,
        gross_pnl_usd=p.get("gross_pnl_usd"), costs_usd=p.get("costs_usd"),
        net_pnl_usd=p.get("net_pnl_usd"), net_return=net, benchmark_return=bench,
        excess_return=None if net is None or bench is None else net - bench,
        peer_return=others,
        peer_excess_return=None if net is None or others is None else net - others,
        params_json=json.dumps(order["params"]),
    )  # fmt: skip


MIN_PEERS = 5  # stocks needed to compare a trade with the other stocks


def test_idea(idea: str, history: PriceHistory, symbols: list[str], *, params: dict | None = None,
              grid: dict | None = None, plan: Plan | None = None, rules: Rules | None = None,
              benchmark: str | None = None, insider_buys: pd.DataFrame | None = None,
              readings: pd.DataFrame | None = None, earlier_trials: int = 0,
              since: date | None = None) -> Study:  # fmt: skip
    """`earlier_trials`: configurations already tried on this dataset; they widen the interval.
    `since`: only purchases from this day on count (paper tracking of one frozen configuration)."""
    plan, rules, audit = plan or Plan(), rules or Rules(), Audit()
    configs = expand(idea, params, grid)
    first, last = span(history, symbols)
    if benchmark is not None and history.series(benchmark) is None:
        raise IdeaError(f"the benchmark {benchmark} has no prices in this dataset")
    if since is None:
        windows = folds(first, last, plan, choosing=len(configs) > 1)
    else:
        if len(configs) != 1:
            raise IdeaError("tracking follows one configuration")
        if not nyse().sessions_between(since, last):
            raise IdeaError(f"no prices yet since {since}: fetch a newer dataset later")
        windows = [Fold(1, None, (since, last))]
    if not windows:
        raise IdeaError("the prices are too short for this plan: use fewer train_months, one "
                        "configuration, or more history")  # fmt: skip
    # signals and sizes read only prices before each entry, so one pass serves every fold
    found: dict[str, list[dict]] = {}
    orders = []
    for cfg in configs:
        key = json.dumps({k: v for k, v in cfg.items() if k not in ("hold_days", "stop_pct")})
        if key not in found:
            found[key] = [s for s in signals(idea, cfg, history, symbols, insider_buys, readings)
                          if first <= s["release_at"].date() < last]  # fmt: skip
        orders.append([make_order(s, cfg, history, rules) for s in found[key]])

    guard = Guard(f"idea {idea}", last, last)
    test_rows, picks = [], []
    for w in windows:
        i, why = choose(configs, orders[: len(configs)], w, history, rules, plan)
        picks.append((w, configs[i], why))
        test_rows += in_test(orders[i], w)
    account = Account(rules.account(), rules.costs, audit)
    start = windows[0].test[0]
    res = run_portfolio(test_rows, history, guard, account, start=start, end=last)

    average = average_return(history, symbols) if len(symbols) >= MIN_PEERS else None
    trades = pd.DataFrame([_trade_row(o, x, history, benchmark, average) for o, x in res.outcomes],
                          columns=TRADE_COLUMNS)  # fmt: skip
    closed = trades[trades["net_pnl_usd"].notna()]
    equity = _curves(res.equity, history, symbols, benchmark, rules.account_usd)
    trials = earlier_trials + len(configs)
    versus, peers = benchmark is not None, len(symbols) >= MIN_PEERS
    # stocks picked today did well in the past, so any rule beats the benchmark with them: a trade
    # has to beat the average of the same stocks over the same days
    column = "peer_excess_return" if peers else "excess_return" if versus else "net_return"
    against = "the average of these stocks" if peers else benchmark
    judged = closed[closed[column].notna()]
    beat = closed["excess_return"].dropna()
    proof = evidence(
        judged[column], judged["entry_session"], trials,
        "net return per trade" + (f" minus {against} over the same days" if against else ""),
        hold_days=max(c["hold_days"] for c in configs),
        trades_without_result=sum(x.entry_fill is not None for _, x in res.outcomes) - len(closed),
        mean_vs_benchmark=float(beat.mean()) if versus and len(beat) else None)  # fmt: skip
    value = equity["backtest_equity_usd"]
    invested = equity["backtest_invested_usd"] / value
    summary = dict(
        label="backtest", idea=idea, symbols=symbols, benchmark=benchmark,
        period=dict(first_test_session=str(equity["date"].iloc[0]), last_session=str(last)),
        configurations=configs, plan=vars(plan) | dict(folds=len(windows)),
        rules=dict(account_usd=rules.account_usd, max_loss_per_trade="1%", max_open_risk="5%",
                   max_positions=account.cfg.max_positions, max_in_one_stock="24%",
                   costs=vars(rules.costs)),
        evidence=proof,
        strategy=performance(value, rules.account_usd) | dict(
            average_invested=float(invested.mean())),
        same_stocks_held=performance(equity["same_stocks_held_usd"], rules.account_usd),
        benchmark_held=performance(equity["benchmark_held_usd"], rules.account_usd)
        if versus else None,
        trades=trade_stats(closed) | dict(
            mean_excess_return=float(beat.mean()) if versus and len(beat) else None),
        signals=dict(total=len(trades), by_status={k: int(v) for k, v in
                                                   trades["status"].value_counts().items()}),
        caveats=list(CAVEATS), disclaimer=DISCLAIMER,
    )  # fmt: skip
    _check_finite(summary)
    return Study(summary, trades, equity, _fold_table(picks, closed, equity, rules), audit)


TRADE_COLUMNS = [
    "label", "event_id", "symbol", "fold", "known_at", "status", "reason", "entry_session",
    "exit_session", "exit_reason", "held_sessions", "entry_px_usd", "exit_px_usd", "shares",
    "notional_usd", "gross_pnl_usd", "costs_usd", "net_pnl_usd", "net_return", "benchmark_return",
    "excess_return", "peer_return", "peer_excess_return", "params_json",
]  # fmt: skip


def _curves(equity: pd.DataFrame, history: PriceHistory, symbols: list[str],
            benchmark: str | None, cash: float) -> pd.DataFrame:  # fmt: skip
    a, b = equity["date"].iloc[0], equity["date"].iloc[-1]
    out = equity.assign(
        same_stocks_held_usd=buy_and_hold(history, symbols, a, b, cash).to_numpy(),
        benchmark_held_usd=buy_and_hold(history, [benchmark], a, b, cash).to_numpy()
        if benchmark
        else math.nan,
    )
    peak = out["backtest_equity_usd"].cummax().clip(lower=cash)
    return out.assign(backtest_drawdown=out["backtest_equity_usd"] / peak - 1.0)


def _fold_table(picks, closed: pd.DataFrame, equity: pd.DataFrame, rules: Rules) -> pd.DataFrame:
    rows, before = [], rules.account_usd
    for w, cfg, why in picks:
        inside = equity[(equity["date"] >= w.test[0]) & (equity["date"] <= w.test[1])]
        if inside.empty:
            continue
        after = float(inside["backtest_equity_usd"].iloc[-1])
        mine = closed[closed["fold"] == w.number]
        rows.append(dict(
            label="backtest", fold=w.number, train_start=w.train and str(w.train[0]),
            train_end=w.train and str(w.train[1]), test_start=str(w.test[0]),
            test_end=str(w.test[1]), params_json=json.dumps(cfg), **why,
            account_return=after / before - 1.0, trades=len(mine),
            mean_net_return=float(mine["net_return"].mean()) if len(mine) else None,
            mean_excess_return=float(mine["excess_return"].mean())
            if mine["excess_return"].notna().any() else None))  # fmt: skip
        before = after
    return pd.DataFrame(rows)


def _check_finite(x, where: str = "summary") -> None:
    if isinstance(x, dict):
        for k, v in x.items():
            _check_finite(v, f"{where}.{k}")
    elif isinstance(x, list | tuple):
        for v in x:
            _check_finite(v, where)
    elif isinstance(x, float) and not math.isfinite(x):
        raise RuntimeError(f"{where} is not a finite number; nothing written")


def screen(idea: str, history: PriceHistory, symbols: list[str], *, params: dict | None = None,
           rules: Rules | None = None, insider_buys: pd.DataFrame | None = None,
           readings: pd.DataFrame | None = None, sessions_back: int = 1) -> dict:  # fmt: skip
    """Stocks whose signal appeared in the last `sessions_back` sessions of the data, with the
    size the house risk rules would allow at the next open."""
    if not 1 <= sessions_back <= 10:
        raise IdeaError("sessions_back must be between 1 and 10")
    rules, cfg, cal = rules or Rules(), check_params(idea, params), nyse()
    _, last = span(history, symbols)
    since = cal.close_at(cal.offset(last, -sessions_back))
    rows = []
    for s in signals(idea, cfg, history, symbols, insider_buys, readings):
        if s["release_at"] <= since:
            continue
        # sized as if entered at the open after the newest bar, whatever day the signal came
        order = make_order(s | {"release_at": max(s["release_at"], cal.close_at(last))}, cfg,
                           history, rules)  # fmt: skip
        match = order["decision"] == "order"
        px = order.get("prev_close_as_traded")
        rows.append(dict(
            symbol=s["symbol"], signal_known_at=s["release_at"].isoformat(),
            signal_strength=s["cluster_value_usd"], passes_risk_filters=match,
            why_not=order["reason"] or None, last_close_usd=px,
            example_size_usd=round(order["notional_usd"], 2) if match else None,
            skip_if_open_above_usd=round(order["limit_px"], 2) if match else None,
            example_stop_usd=round(px * (1 - cfg["stop_pct"]), 2) if match else None,
            example_exit_after_sessions=cfg["hold_days"]))  # fmt: skip
    rows.sort(key=lambda r: (not r["passes_risk_filters"], -r["signal_strength"], r["symbol"]))
    return dict(idea=idea, params=cfg, data_through=str(last), matches=rows)
