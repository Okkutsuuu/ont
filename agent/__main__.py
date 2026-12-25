"""python -m agent agents | stocks | team | blind | demo | check | serve | tools | call <tool>"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import re
import sys
import time
from datetime import UTC, datetime, timedelta

from agent import (  # noqa: F401  (board adds its tools to TOOLS)
    agents,
    blind,
    board,
    choice,
    outside,
    satellite,
    talk,
    team,
)
from agent.public_data import DataError, PublicData
from agent.tools import TOOLS
from agent.workspace import Workspace, WorkspaceError
from engine.snapshot import SnapshotError
from paper import tools as _paper  # noqa: F401  (adds its tools to TOOLS)

OPEN_SOURCES = {"wikipedia_views": ("Apple Inc.", None), "short_volume": ("AAPL", None),
                "futures_positions": ("067651", None), "ship_calls": ("chokepoint1", None),
                "news": ('"Delta Air Lines"', "volume"),
                "company_figures": ("AAPL", "sales_growth"), "earnings_dates": ("AAPL", None),
                "short_interest": ("AAPL", "days_to_cover")}  # fmt: skip
QUARTERLY = ("company_figures", "earnings_dates")


class _NoCache:
    def table(self, file, load):
        return load()


def _probe(data: PublicData, name: str, item, measure: str | None) -> str:
    today = datetime.now(UTC).date()
    since = today - timedelta(
        days=14 if name == "short_volume" else 200 if name in QUARTERLY else 60)  # fmt: skip
    got = outside.SOURCES[name].read(
        outside.Fetch(data, _NoCache(), today, measure), "AAPL", item, since)  # fmt: skip
    if got.empty:
        raise DataError("answered, but with no readings")
    return f"{len(got)} readings, newest about {got['observed_on'].iloc[-1]}"


def check(data: PublicData) -> int:
    """One small download per source: what works, and what is missing for the rest."""
    today = datetime.now(UTC).date()
    recent = today - timedelta(days=180)
    probes = {
        "SEC company list": lambda: data.company("AAPL")[1],
        "SEC company figures": lambda: f"{len(data.company_facts('AAPL')['facts'])} kinds",
        "SEC single insider filings": lambda:
            f"{data.insider_purchases('INTC', recent)[1]['filings_read']} read",
        "SEC quarterly insider file": lambda:
            f"{len(data.insider_quarter(max(data.insider_quarters().items())[1]))} purchases",
        "Daily prices": lambda: f"{len(data.daily_prices('SPY', recent))} days",
        "Satellite pictures": lambda: "picture of "
            f"{satellite.picture(data, satellite.Place(33.74, -118.26), today)[1].day}",
    }  # fmt: skip
    for name, (item, measure) in OPEN_SOURCES.items():
        probes[f"Open source {name}"] = functools.partial(_probe, data, name, item, measure)
    failed = 0
    for name, probe in probes.items():
        try:
            print(f"ok      {name}: {probe()}")
        except DataError as err:
            failed += 1
            print(f"FAILED  {name}: {err}")
    return 1 if failed else 0


def stocks(name: str, symbols: list[str], start: str, benchmark: str, insiders: bool,
           sleep=time.sleep) -> int:  # fmt: skip
    """fetch_dataset until it is ready; the free price key allows eight downloads a minute."""
    ready, stuck, symbols, missing = -1, 0, [s.upper() for s in symbols], []
    most = max(1, len(symbols) // 5)  # more than that is a fault, not a few old companies
    while True:
        got = TOOLS["fetch_dataset"](name, symbols, start, benchmark, insiders, missing)
        gone = re.match(r"(?:prices for )?([A-Z0-9.-]+): (not available|no usable bars|not in the)",
                        got.get("error", ""))  # fmt: skip
        if gone and gone[1] in symbols and gone[1] != benchmark and len(symbols) > 1 \
                and len(missing) < most:  # fmt: skip
            print(f"...     leaving out {gone[1]}: {got['error']}", flush=True)
            symbols, missing = [s for s in symbols if s != gone[1]], [*missing, gone[1]]
            continue
        if "error" in got:
            print(f"FAILED  {got['error']}", file=sys.stderr)
            return 1
        if got["status"] == "ready":
            d = got["dataset"]
            print(
                f"ready   {name}: {len(d['symbols'])} stocks, {d['first_bar']} to {d['last_bar']}"
            )
            if missing:
                print(f"        left out, and noted in every result: {', '.join(missing)}")
            return 0
        stuck = stuck + 1 if got["files_ready"] <= ready else 0
        ready = got["files_ready"]
        if stuck == 3:  # a daily limit, not the one per minute
            print("The provider still refuses. Run the same command later; what is downloaded "
                  "today is kept until tomorrow.", file=sys.stderr)  # fmt: skip
            return 1
        limited = "limit" in got["reason"]
        print(f"...     {ready} files so far" + (", waiting a minute for the free limit"
                                                 if limited else ""), flush=True)  # fmt: skip
        if limited:
            sleep(61)


def demo(say=lambda words: None) -> list[dict]:
    """The made-up market, if it is not there yet, and two ideas tested on it. say: is told each
    step."""
    say("1 of 3  making up the prices of twelve stocks")
    TOOLS["demo_dataset"]()
    say("2 of 3  testing breakout on them, with three settings")
    first = TOOLS["test_idea"]("demo", "breakout", grid={"hold_days": [10, 20, 40]})
    say("3 of 3  testing insider buying on them")
    return [first, TOOLS["test_idea"]("demo", "insider_buying")]


def who_works(picks: list, a: argparse.Namespace, effort: str | None = None) -> dict:
    """For whoever follows the run: the agents, and the spending cap if it holds for all of them."""
    names = [agents.NAMES[name] for name, _ in picks]
    asked_for = dict(model=picks[0][1] if len(picks) == 1 else None, effort=effort)
    return dict(by=names, budget=a.budget if set(names) == {"Claude"} else None) | {
        k: v for k, v in asked_for.items() if v}  # fmt: skip


def main(argv: list[str] | None = None, prog: str = "python -m agent") -> int:
    ap = argparse.ArgumentParser(prog=prog, description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="MCP server (stdio; --http for a local web address)")
    serve.add_argument("--http", action="store_true")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument(
        "--role", choices=("all", "proposer", "orchestrator", "blind"), default="all"
    )
    crew = sub.add_parser("team", help="agents propose ideas, one orchestrator tests and tracks")
    crew.add_argument("--dataset", required=True)
    crew.add_argument("--agents", type=int, choices=range(1, 7), default=3)
    crew.add_argument("--rounds", type=int, default=1, help="0 keeps going until you stop it")
    crew.add_argument("--every", type=float, default=0, help="minutes to wait between rounds")
    crew.add_argument("--ideas", type=int, choices=range(1, 6), default=2, help="per agent, round")
    crew.add_argument("--budget", type=float,
                      help="most dollars per agent and round (Claude only): 1, or more at a high "
                      "effort")  # fmt: skip
    crew.add_argument("--model")
    test = sub.add_parser("blind", help="agents practise on past moments they cannot recognise")
    test.add_argument("--dataset", required=True)
    test.add_argument("--series", nargs="*",
                      help="saved series to show; without this, those that fit")  # fmt: skip
    test.add_argument("--rounds", type=int, choices=range(0, 31), default=2, metavar="0-30")
    test.add_argument("--size", type=int, choices=range(1, 11), default=1, metavar="1-10",
                      help="this many times the 40 + 40 + 60 questions")  # fmt: skip
    test.add_argument("--at-once", type=int, choices=range(1, 11), default=blind.AT_ONCE,
                      metavar="1-10", help="agents working side by side")  # fmt: skip
    test.add_argument("--no-final", action="store_true", help="practise, keep the final test shut")
    test.add_argument("--days", type=int, choices=range(5, 61), default=20, metavar="5-60",
                      help="trading days each call looks ahead")  # fmt: skip
    test.add_argument("--seed", type=int, default=1, help="another number draws other questions")
    test.add_argument("--budget", type=float,
                      help="most dollars per agent run (Claude only): 0.50, or more at a high "
                      "effort")  # fmt: skip
    test.add_argument("--model")
    crew.add_argument("--agent", nargs="+", metavar="NAME",
                      help="claude, codex, grok, or claude:opus with a model; several share the "
                      "work. Without it: the first one ready, the others after")  # fmt: skip
    test.add_argument("--agent", nargs=1, metavar="NAME",
                      help="claude, codex or grok; one test is always one agent")  # fmt: skip
    for runs in (crew, test):
        runs.add_argument("--effort", metavar="LEVEL",
                          help="how hard it thinks, such as low or high")  # fmt: skip
        runs.add_argument("--pay-per-use", action="store_true",
                          help="allow an API key, which is billed, not a plan")  # fmt: skip
    who = sub.add_parser("agents", help="which AI agents are ready, and how much plan is left")
    who.add_argument("--json", action="store_true")
    get = sub.add_parser("stocks", help="download real stocks into a dataset, waiting as needed")
    get.add_argument("name", help="a name for the dataset, such as my-stocks")
    get.add_argument("symbols", nargs="+")
    get.add_argument("--start", default="2012-01-01")
    get.add_argument("--benchmark", default="SPY")
    get.add_argument("--insiders", action="store_true", help="add insider purchases (SEC)")
    sub.add_parser("demo", help="make the synthetic demo dataset and test two ideas on it")
    sub.add_parser("check", help="try each live data source with your own settings")
    sub.add_parser("tools", help="list the tools")
    call = sub.add_parser("call", help="run one tool and print its JSON answer")
    call.add_argument("tool", choices=sorted(TOOLS))
    call.add_argument("arguments", nargs="?", default="{}")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        from agent.server import build

        if a.http:  # this computer only, and there is no login
            print("Other programs here can use this address: no paper account.", file=sys.stderr)
            build(a.role, trades=False).run(
                transport="streamable-http", host="127.0.0.1", port=a.port
            )
            return 0
        line = None if a.role == "blind" else talk.line_from_env(Workspace())
        with line or contextlib.nullcontext():
            build(a.role, line).run()
        return 0
    if a.cmd == "stocks":
        try:
            return stocks(a.name, a.symbols, a.start, a.benchmark, a.insiders)
        except KeyboardInterrupt:
            print("stopped; the same command continues where it was", file=sys.stderr)
            return 1
    if a.cmd == "agents":
        rows = agents.status()
        print(json.dumps(rows, indent=2) if a.json else agents.table(rows))
        return 0 if any(r["ready"] for r in rows) else 1
    if a.cmd in ("team", "blind"):
        try:
            picks, effort = choice.settle(a, 1.0 if a.cmd == "team" else 0.5)
        except agents.AgentError as err:
            if prog == "ont" and isinstance(err, agents.NoneReady):
                raise  # ontivum/cli.py says what to do about it
            print(f"stopped before any agent ran: {err}", file=sys.stderr)
            return 1
    if a.cmd == "blind":
        sizes = {k: v * a.size for k, v in blind.SIZES.items()}
        n = blind.runs_needed(a.rounds, sizes)
        cap = f", at most ${n * a.budget:.2f} in all" if picks[0][0] == "claude" else ""
        print(f"{n} runs of {agents.NAMES[picks[0][0]]}{cap}")
        # two agents in one test could not be compared
        one = agents.Crew(picks[:1], a.budget, effort=effort)
        try:
            with talk.open_run(Workspace(), "blind", dataset=a.dataset,
                               **who_works(picks[:1], a, effort)):  # fmt: skip
                return blind.train(a.dataset, a.series, a.rounds, a.days, a.seed,
                                   lambda prompt: one.work("blind", prompt), sizes,
                                   functools.partial(print, flush=True),
                                   a.at_once, not a.no_final, who=picks[0][0])  # fmt: skip
        except (WorkspaceError, SnapshotError, KeyboardInterrupt) as err:
            print(f"stopped: {err}", file=sys.stderr)
            return 1
    if a.cmd == "team":
        try:
            several = agents.Crew(picks, a.budget, share=bool(a.agent), say=talk.say_and_note,
                                  effort=effort)  # fmt: skip
            with talk.open_run(Workspace(), "team", dataset=a.dataset, rounds=a.rounds,
                               **who_works(picks, a, effort)):  # fmt: skip
                return team.team(a.dataset, a.agents, a.rounds, a.every, a.ideas, several)
        except (WorkspaceError, KeyboardInterrupt) as err:
            print(f"stopped: {err}", file=sys.stderr)
            return 1
    if a.cmd == "check":
        return check(PublicData())
    if a.cmd == "tools":
        for name, fn in TOOLS.items():
            print(f"{name:18} {fn.__doc__.splitlines()[0]}")
        return 0
    if a.cmd == "demo":
        for r in demo():
            print(r["run"], "SYNTHETIC", r["evidence"]["verdict"])
        return 0
    try:
        out = TOOLS[a.tool](**json.loads(a.arguments))
    except (json.JSONDecodeError, TypeError) as err:
        print(f"bad arguments: {err}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2))
    return 1 if "error" in out else 0


if __name__ == "__main__":
    sys.exit(main())
