"""What the screens show, as plain JSON-ready data. Nothing here knows about colours or widths.

ontivum/plain.py prints these for a normal terminal or a pipe, ontivum/app.py draws them full
screen, and `--json` prints them as they are.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from agent import agents as all_agents
from agent import choice
from agent.board import board
from agent.workspace import Dataset, Workspace, WorkspaceError
from engine.metrics import t_quantile
from paper import trades as paper_trades
from paper.broker import PaperAccount

BEFORE, AFTER = 40, 25  # sessions of price shown around one trade


def newest_dataset(ws: Workspace) -> str:
    """The dataset to use when none is named: the one made last."""
    have = ws.datasets()
    if not have:
        raise WorkspaceError("There are no prices yet. `ont demo` makes some up to try things on, "
                             "and `ont stocks AAPL MSFT` downloads real ones.")  # fmt: skip
    return max(have, key=lambda d: d["created_at"])["dataset"]


def find_run(ws: Workspace, which: str | None = None, dataset: str | None = None) -> dict:
    """The newest saved test, or the one that `which` names: an idea, a run, or its number in the
    list that `runs` prints."""
    runs = every = [r for r in ws.runs() if dataset in (None, r["dataset"])]
    if which is not None and which.isdigit() and len(which) < 6:
        runs = every[int(which) - 1 : int(which)] if int(which) else []
    elif which is not None:
        idea = which.lower().replace("-", "_")
        runs = [r for r in every if which == r["run"] or idea == r["idea"]]
    if runs:
        return runs[0]
    on = f" on {dataset}" if dataset else ""
    if not every:
        raise WorkspaceError(f"Nothing has been tested{on} yet. `ont test breakout` tests an idea; "
                             "`ont demo` makes up prices for it.")  # fmt: skip
    if which.isdigit() and len(which) < 6:
        raise WorkspaceError(f"There is no test number {which}. `ont runs` lists all "
                             f"{len(every)}.")  # fmt: skip
    have = ", ".join(dict.fromkeys(r["idea"].replace("_", " ") for r in every))
    raise WorkspaceError(f"No test of {which}{on}. Tested so far: {have}.")


def _number(x) -> float | None:
    return None if pd.isna(x) else float(x)


def totals(closed: pd.DataFrame) -> dict:
    pnl, ret = closed["net_pnl_usd"], closed["net_return"]
    return dict(
        trades=len(closed), wins=int((pnl > 0).sum()), losses=int((pnl < 0).sum()),
        profit_usd=float(pnl.sum()), costs_usd=float(closed["costs_usd"].sum()),
        average_win=_number(ret[pnl > 0].mean()), average_loss=_number(ret[pnl < 0].mean()),
        best=_number(ret.max()), worst=_number(ret.min()))  # fmt: skip


def why_sold(reason: str) -> str:
    return next((k for k in ("stop", "delisted") if reason.startswith(k)), "time")


def _trades(closed: pd.DataFrame) -> list[dict]:
    return [dict(
        id=t.event_id, stock=t.symbol, bought=t.entry_session, sold=t.exit_session,
        days=int(t.held_sessions), why_sold=why_sold(t.exit_reason),
        result="win" if t.net_pnl_usd > 0 else "loss" if t.net_pnl_usd < 0 else "even",
        buy_price=t.entry_px_usd, sell_price=t.exit_px_usd, put_in_usd=t.notional_usd,
        **{"return": t.net_return}, money_usd=t.net_pnl_usd, costs_usd=t.costs_usd,
        benchmark_return=_number(t.benchmark_return), peers_return=_number(t.peer_return),
        settings=json.loads(t.params_json))
        for t in closed.itertuples()]  # fmt: skip


def _closed(ws: Workspace, run: dict) -> pd.DataFrame:
    """The finished trades of a test, in the order they were sold."""
    table = pd.read_parquet(ws.run_folder(run["run"]) / "trades.parquet")
    table = table[table["net_pnl_usd"].notna()]
    return table.sort_values(["exit_session", "entry_session", "symbol"], kind="stable")


def _test(ws: Workspace, run: dict) -> dict:
    start, proof = run["rules"]["account_usd"], run["evidence"]
    held = (run["benchmark_held"] or {}).get("total_return")
    on_paper = {c["run"] for x in board(ws).values() for c in x["checks"]}
    return dict(
        run=run["run"], idea=run["idea"], dataset=run["dataset"], synthetic=run["synthetic"],
        kind="tracked on paper" if run["run"] in on_paper else "backtest",
        created_at=run["created_at"], first_day=run["period"]["first_test_session"],
        last_day=run["period"]["last_session"], settings_tried=run["configurations"],
        settings=run["configurations"][0], settings_vary=len(run["configurations"]) > 1,
        verdict=proof["verdict"], meaning=proof["meaning"],
        edge={k: proof.get(k) for k in ("mean", "low", "high")}, against=_against(proof),
        first_luck=_luck(proof, 1), luck=_luck(proof, proof["configurations_tried"]),
        symbols=run["symbols"],
        counted_tries=proof["configurations_tried"], start_usd=start,
        account_usd=start * (1 + run["strategy"]["total_return"]),
        average_invested=run["strategy"]["average_invested"], benchmark=run["benchmark"],
        benchmark_profit_usd=None if held is None else start * held)  # fmt: skip


def _against(proof: dict) -> str:
    """What each trade was held against over the same days: the same stocks, the ticker of a
    benchmark, or nothing."""
    _, _, words = proof["measure"].partition(" minus ")
    words = words.removesuffix(" over the same days")
    return "same stocks" if words == "the average of these stocks" else words


def _luck(proof: dict, tries: int) -> float | None:
    """How far off the average trade can be by luck alone, after so many tries."""
    if proof["low"] is None or not proof.get("error"):
        return None
    return t_quantile(0.05 / (2 * tries), proof["entry_months"] - 1) * proof["error"]


def _said_before(ws: Workspace, run: dict) -> str | None:
    """Another verdict that this same test got earlier, when fewer ideas had been tried."""
    for r in ws.runs():
        if r["run"] <= run["run"] and all(
                r[k] == run[k] for k in ("idea", "dataset", "configurations")):  # fmt: skip
            file = ws.run_folder(r["run"]) / "summary.json"
            said = json.loads(file.read_text())["evidence"]["verdict"]
            if said != run["evidence"]["verdict"]:
                return said
    return None


def trades(ws: Workspace, run: dict, *, last: int | None = None, stock: str | None = None,
           only: str | None = None) -> dict:  # fmt: skip
    """One test and its trades, newest first. `totals` always covers the whole test, so a filtered
    list cannot pass for the result; `shown` covers the trades that were asked for, of which only
    the `last` ones may be listed."""
    closed = _closed(ws, run)
    some = closed if stock is None else closed[closed["symbol"] == stock.upper()]
    if only:
        some = some[some["net_pnl_usd"] > 0 if only == "win" else some["net_pnl_usd"] < 0]
    if stock and not len(some):
        have = ", ".join(sorted(closed["symbol"].unique())[:12])
        raise WorkspaceError(f"This test has no {only or 'trade'} in {stock.upper()}. "
                             f"It traded {have}.")  # fmt: skip
    listed = some if last is None else some.tail(last)
    about = " in ".join(x for x in (dict(win="wins", loss="losses").get(only, "trades"),
                                    stock and stock.upper()) if x)  # fmt: skip
    return dict(test=_test(ws, run), totals=totals(closed), shown=totals(some), about=about,
                trades=_trades(listed)[::-1], said_before=_said_before(ws, run))  # fmt: skip


def periods(ws: Workspace, run: dict) -> dict:
    """A test with the result of each test period."""
    folder, closed = ws.run_folder(run["run"]), _closed(ws, run)
    rows = []
    for f in pd.read_parquet(folder / "folds.parquet").itertuples():
        t = totals(closed[closed["fold"] == f.fold])
        rows.append(dict(first_day=f.test_start, last_day=f.test_end, wins=t["wins"],
                         losses=t["losses"], account_return=f.account_return,
                         settings=json.loads(f.params_json)))  # fmt: skip
    return dict(test=_test(ws, run), totals=totals(closed), periods=rows,
                said_before=_said_before(ws, run))  # fmt: skip


def deck(ws: Workspace, run: dict) -> dict:
    """Everything on the trades screen: the test, its account over time, and the agents' board."""
    out = trades(ws, run)
    table = pd.read_parquet(ws.run_folder(run["run"]) / "equity.parquet")
    held = table["benchmark_held_usd"]
    by_stock = {}
    for t in out["trades"]:
        mine = by_stock.setdefault(t["stock"], dict(stock=t["stock"], wins=0, losses=0))
        mine["wins"] += t["result"] == "win"
        mine["losses"] += t["result"] == "loss"
    ideas = list(board(ws).values())[::-1]
    return out | dict(
        curve=dict(days=table["date"].astype(str).tolist(),
                   account_usd=table["backtest_equity_usd"].tolist(),
                   benchmark_usd=held.tolist() if held.notna().all() else None),
        by_stock=sorted(by_stock.values(), key=lambda s: (s["losses"] - s["wins"], s["stock"])),
        board=[{k: x.get(k) for k in ("title", "idea", "agent", "state", "verdict", "reason")}
               for x in ideas],
        tests=[dict(run=r["run"], idea=r["idea"], dataset=r["dataset"],
                    verdict=r["evidence"]["verdict"]) for r in ws.runs()])  # fmt: skip


def prices_around(data: Dataset, trade: dict) -> dict:
    """Closing prices from a while before a trade to a while after it."""
    s = data.history.series(trade["stock"])
    a, b = (int(np.searchsorted(s.dates, np.datetime64(trade[k], "D"))) for k in ("bought", "sold"))
    part = slice(max(0, a - BEFORE), b + AFTER)
    return dict(days=[str(d) for d in s.dates[part]], close=s.close[part].tolist(),
                bought=a - part.start, sold=b - part.start)  # fmt: skip


def runs(ws: Workspace, limit: int) -> dict:
    return dict(tests=[_test(ws, r) | dict(totals=totals(_closed(ws, r)))
                       for r in ws.runs()[:limit]])  # fmt: skip


def paper(ws: Workspace, news: list[str] = (), problems: list[str] = (),
          connected: bool | None = None) -> dict:  # fmt: skip
    """The paper trades: pretend money, real prices. `totals` counts what is sold apart from what
    could still turn."""
    rows = paper_trades.trades(ws)
    ended, still = ([r for r in rows if (r["result"] in ("open", "waiting")) == x]
                    for x in (False, True))  # fmt: skip
    return dict(
        trades=rows, news=list(news), problems=list(problems),
        waiting_for_you=paper_trades.waiting(ws),
        connected=PaperAccount().connected() if connected is None else connected,
        totals=dict(wins=sum(r["result"] == "win" for r in ended),
                    losses=sum(r["result"] == "loss" for r in ended), open=len(still),
                    profit_usd=sum(r["money_usd"] or 0 for r in ended),
                    open_profit_usd=sum(r["money_usd"] or 0 for r in still)))  # fmt: skip


def agents(ws: Workspace) -> dict:
    """Every agent on this computer: ready or not, whose plan pays and what is left of it, what
    can be picked, and what the runs started from here used in the last 7 days."""
    used = choice.spent(ws)
    rows = []
    for r in all_agents.status():
        models = choice.offers(r["agent"]) if r["installed"] else {}
        rows.append(r | dict(models={k: list(v) for k, v in models.items()},
                             used=used.get(r["agent"])))  # fmt: skip
    return dict(chosen=choice.chosen(), days=7, agents=rows)


def home(ws: Workspace) -> dict:
    tested, ideas = ws.runs(), board(ws).values()
    return dict(
        datasets=[{k: d[k] for k in ("dataset", "symbols", "first_bar", "last_bar", "synthetic")}
                  for d in ws.datasets()],
        tests=len(tested), newest=trades(ws, tested[0], last=0) if tested else None,
        board={s: sum(x["state"] == s for x in ideas)
               for s in ("proposed", "tested", "tracking", "closed")})  # fmt: skip
