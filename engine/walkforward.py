"""Walk-forward folds: choose parameters on the past, measure them on the period that follows.

A fold's training runs see a price history that ends the day before its test window: the exit cap
of the training guard is that day, so the engine itself refuses any trade whose exit would reach
the test window. Test windows follow each other without overlap.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from itertools import product

import pandas as pd

from engine.account import Account
from engine.guards import Guard
from engine.ideas import IdeaError, Rules, check_params
from engine.portfolio import run_portfolio
from engine.prices import PriceHistory

MAX_CONFIGS = 24


@dataclass(frozen=True)
class Plan:
    train_months: int = 36
    test_months: int = 12
    anchored: bool = False  # True: training always starts at the first usable day
    min_train_trades: int = 10

    def __post_init__(self) -> None:
        for name, low, high in (("train_months", 6, 120), ("test_months", 1, 60),
                                ("min_train_trades", 1, 1000)):  # fmt: skip
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise IdeaError(f"{name} must be a whole number between {low} and {high}")


@dataclass(frozen=True)
class Fold:
    number: int
    train: tuple[date, date] | None  # None: one configuration, nothing to choose
    test: tuple[date, date]  # both ends included


def expand(idea: str, params: dict | None, grid: dict | None) -> list[dict]:
    """The configurations to try: params, then every combination of the grid values."""
    if not grid:
        return [check_params(idea, params)]
    for name, values in grid.items():
        if not isinstance(values, list) or not values:
            raise IdeaError(f"grid value for {name} must be a non-empty list")
    combos = 1
    for values in grid.values():
        combos *= len(values)
    if combos > MAX_CONFIGS:
        raise IdeaError(f"the grid has {combos} configurations; the limit is {MAX_CONFIGS}")
    out = []
    for chosen in product(*grid.values()):
        full = check_params(idea, (params or {}) | dict(zip(grid, chosen, strict=True)))
        if full not in out:
            out.append(full)
    return out


def _plus_months(d: date, months: int) -> date:
    return (pd.Timestamp(d) + pd.DateOffset(months=months)).date()


def folds(first: date, last: date, plan: Plan, choosing: bool) -> list[Fold]:
    """Consecutive test windows from first..last; with a choice to make, the first one starts
    after train_months."""
    out: list[Fold] = []
    origin = _plus_months(first, plan.train_months) if choosing else first
    while True:
        start = _plus_months(origin, plan.test_months * len(out))
        if start > last:
            return out
        stop = min(_plus_months(origin, plan.test_months * (len(out) + 1)) - timedelta(1), last)
        train = None
        if choosing:
            begin = first if plan.anchored else max(first, _plus_months(start, -plan.train_months))
            train = (begin, start - timedelta(1))
        out.append(Fold(len(out) + 1, train, (start, stop)))


def choose(configs: list[dict], orders: list[list[dict]], fold: Fold, history: PriceHistory,
           rules: Rules, plan: Plan) -> tuple[int, dict]:  # fmt: skip
    """Index of the configuration with the best mean net return per training trade. One with
    fewer than min_train_trades cannot win; if none qualifies the first configuration is used."""
    if fold.train is None:
        return 0, dict(train_trades=None, train_mean_net_return=None, chosen_by="only one")
    begin, end = fold.train
    guard = Guard("walk-forward training", end, end)
    best, best_mean, best_n = None, 0.0, 0
    for i, rows in enumerate(orders):
        account = Account(rules.account(), rules.costs)
        inside = [o for o in rows if begin <= o["entry_session"] <= end]
        # flag_after=1: the post-entry break flag is a report field and costs time here
        res = run_portfolio(inside, history, guard, account, flag_after=1)
        rets = [o.pnl()["net_return_on_notional"] for _, o in res.outcomes if o.pnl()]
        if len(rets) < plan.min_train_trades:
            continue
        mean = sum(rets) / len(rets)
        if best is None or mean > best_mean:
            best, best_mean, best_n = i, mean, len(rets)
    if best is None:
        return 0, dict(train_trades=None, train_mean_net_return=None,
                       chosen_by="default: too few training trades")  # fmt: skip
    return best, dict(train_trades=best_n, train_mean_net_return=best_mean,
                      chosen_by="best training mean")  # fmt: skip


def in_test(rows: list[dict], fold: Fold) -> list[dict]:
    """The orders entered in the fold's test window, labelled with the fold."""
    begin, end = fold.test
    return [o | {"fold": fold.number} for o in rows if begin <= o["entry_session"] <= end]
