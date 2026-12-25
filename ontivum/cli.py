"""The `ont` command, `ontivum` in full.

    ont                      full screen: ask, type a command, watch the agents, see every trade
    ont "is Tesla cheap?"    the same, starting with a question
    ont trades --plain       the same things as lines, for a normal terminal
    ont trades --json        or as data, for another program

What the engine already does (team, blind, stocks, serve ...) goes straight to agent/__main__.py,
so its options are the same here. Tests never place an order. A paper trade goes to Alpaca's paper
account, and only after the person's own yes; real money cannot be reached.

It keeps its data in ~/.ontivum. ONT_HOME picks another folder.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import getpass
import json
import os
import re
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from importlib import metadata
from pathlib import Path

from agent import agents, choice, talk
from agent.__main__ import demo as make_demo
from agent.__main__ import main as engine
from agent.__main__ import who_works
from agent.public_data import DataError
from agent.tools import TOOLS
from agent.workspace import Workspace, WorkspaceError
from engine.ideas import EXIT_PARAMS, IDEAS
from engine.research import DISCLAIMER
from ontivum import commands, keys, plain, views
from paper import __main__ as paper_command
from paper import history as paper_history
from paper import tools as paper_tools
from paper import trades as paper_trades
from paper.broker import PaperError

ENGINE = {
    "stocks": "download real prices: ont stocks AAPL MSFT",
    "team": "agents propose ideas, one of them tests",
    "blind": "agents practise on past charts without names",
    "check": "try each live data source",
    "serve": "give the tools to your own agent (MCP server)",
    "tools": "list those tools",
    "call": "run one tool and print its JSON",
}
MY_STOCKS = "my-stocks"
ASK = """You are the assistant inside ontivum, a stock research tool that a person runs on their own
computer. They talk to you as they would to a colleague: they ask what you think, and they tell you
what to do. Do it with the tools, and answer in under 150 words without headings.

- Everything here answers one question: is this stock idea real, or just luck? Most ideas turn out
  to be luck. When one does, say so plainly.
- Write the way a person talks: plain words, short sentences, no hype. If someone who never bought
  a stock would not get a sentence, say it more simply.
- They may ask what looks good. Suggest what is worth a look, from what the tools show, and say how
  sure that is: first whether it did better than luck, then wins, losses and what they would have
  had by just holding the market. Say what would prove you wrong.
- It is an experiment and a suggestion, not financial advice, and the decision is theirs. Never
  promise a return, and never say that this tool works or beats the market.
- Read a saved test instead of testing again: each new test raises the bar for all later ideas on
  the same stocks. Say so before you run one they did not ask for.
- When they tell you to trade, write the ticket with the prepare_paper tools. ontivum then shows it
  and asks them itself. You cannot say yes for them, and a yes they write to you places nothing: if
  they do, tell them to type confirm. Say in one sentence what the ticket is for, not all of it.
- Asked how a stock did over the years, call price_history. It works without a dataset. Give one
  line for each year; those lines do not count toward the 150 words. If it finds no prices, tell
  them what is missing and how to get it, never numbers from memory.
- Say when prices are made up. {dataset}
- Answer in the language they write in.
- They can also type a command themselves. Name it when it is the quicker way: test, trades, team
  (several agents look for ideas), history TSLA, stocks AAPL MSFT (real prices), account (connect
  the paper account), paper (their paper trades), agents (who answers), help.
{before}
They say:

{question}"""
BEFORE = """
What was said before, oldest first:
{said}
"""
INSTALLER = "https://raw.githubusercontent.com/okkutsuuu/ont/main/install.sh"
# $0: the installer's address
UPDATE_WEB = 'new=$(curl --proto "=https" -fsSL "$0") && exec sh -c "$new"'
UPDATE = 'git -C "$0" pull --ff-only && exec sh "$0/scripts/install.sh"'  # $0: the folder
REMEMBERED = 12  # messages of the conversation that the assistant is shown again


def _ask_tool(name: str, *args, **kwargs) -> dict:
    out = TOOLS[name](*args, **kwargs)
    if "no SEC insider purchases" in out.get("error", ""):
        mine = next((d["symbols"] for d in Workspace().datasets() if d["dataset"] == args[0]), [])
        few = " ".join(mine if 0 < len(mine) < 9 else ["AAPL", "MSFT"])
        raise WorkspaceError(
            "These prices came without the insider purchases, which are public at the SEC. "
            f"Get both at once: `ont stocks {few} --insiders`."
        )
    if "error" in out:
        raise WorkspaceError(out["error"])
    return out


def _show(a: argparse.Namespace, view: dict, look: Callable[[dict], str]) -> None:
    if a.json:
        print(json.dumps(view | dict(simulated=True, disclaimer=DISCLAIMER), indent=2))
    else:
        print(plain.wrapped(look(view)))
        if not plain.inside():  # there every screen has it in its last line
            print(f"\n{plain.NOTICE}")


class Usage(WorkspaceError):
    """The line was not written the way the command needs it. Ends with 2, as shells expect."""


def setting(text: str) -> tuple[str, list]:
    """`hold_days=40` sets a value, `hold_days=10,20,40` tries each of them."""
    key, eq, values = text.partition("=")
    if not (key and eq and values):
        if idea := commands.idea_name([text])[0]:
            raise Usage(f"One idea at a time. Test this one, and after that {plain.name(idea)}.")
        if commands.is_stock(text.upper()):
            raise Usage("A test always uses every stock in your prices: one stock alone can't show "
                        f"whether it was luck. Leave {text} out, and look at its trades "
                        "afterwards.")  # fmt: skip
        raise Usage(f"Write a setting like hold_days=40, not {text}.")

    def value(v: str):
        share = key in commands.SHARES and v.endswith("%")
        try:
            x = float(v.rstrip("%" * share)) if share or "." in v or "e" in v.lower() else int(v)
        except ValueError:
            return v
        return x / 100 if share or key in commands.SHARES and x >= 5 else x  # 10 means 10% there

    return key, [value(v) for v in values.split(",")]


def _params(idea: str, settings: list[str]) -> tuple[dict, dict]:
    all_ = dict(setting(s) for s in settings)
    known = [*IDEAS[idea].params, *EXIT_PARAMS]
    for key in all_:
        if key not in known:
            close = commands.near(key, known, 0.5)
            meant = f"Did you mean {close}? " if close else ""
            raise Usage(f"{plain.name(idea).capitalize()} has no setting {key}. {meant}"
                        f"It has {', '.join(known)}.")  # fmt: skip
        param = (IDEAS[idea].params | EXIT_PARAMS)[key]
        for x in all_[key]:
            if (far := commands.limits(key, param)) and isinstance(x, int | float) \
                    and not param.low <= x <= param.high:  # fmt: skip
                raise Usage(f"{key} goes from {far}. Such as {key}={param.default:g}.")
    return ({k: v[0] for k, v in all_.items() if len(v) == 1},
            {k: v for k, v in all_.items() if len(v) > 1})  # fmt: skip


def _idea(words: list[str], command: str) -> tuple[str, list[str]]:
    """The idea a line names, also with spaces in it, and the settings after it."""
    idea, rest = commands.idea_name(words)
    if idea:
        return idea, rest
    names = [i.replace("_", " ") for i in IDEAS]
    if not words:
        raise Usage(
            f"Which idea? For example: `ont {command} breakout`.\n"
            f"You can {command}: {', '.join(names)}. `ont ideas` explains them."
        )
    close = commands.near(words[0], [n.split()[0] for n in names], 0.6)
    meant = next((n for n in names if n.split()[0] == close), None)
    what = f"Did you mean {meant}? " if meant else ""
    stock = ""
    if not meant and re.fullmatch(r"[A-Za-z]{1,5}", words[0]):
        stock = f"To see what {words[0].upper()} did, use `ont history {words[0].upper()}`. "
    raise Usage(f"{words[0]} is not an idea you can {command}. {what}{stock}"
                f"The ideas are {', '.join(names)}.")  # fmt: skip


# --- commands ------------------------------------------------------------------------------------


def home(a, ws: Workspace) -> None:
    _show(a, views.home(ws), plain.home)


def demo(a, ws: Workspace) -> None:
    have = any(d["dataset"] == "demo" for d in ws.datasets()) and {
        "breakout",
        "insider_buying",
    } <= {r["idea"] for r in ws.runs() if r["dataset"] == "demo"}
    say = functools.partial(print, file=sys.stderr if a.json else sys.stdout, flush=True)
    if have:
        say("The made-up prices and their two tests are here already.")
    else:
        make_demo(say)
    say()
    _show(a, views.home(ws), plain.home)


def data(a, ws: Workspace) -> None:
    _show(a, dict(datasets=ws.datasets()), plain.data)


def ideas(a, ws: Workspace) -> None:
    _show(a, dict(ideas=_ask_tool("list_ideas")["ideas"]), plain.ideas)


def test(a, ws: Workspace) -> None:
    idea, rest = _idea(a.idea, "test")
    params, grid = _params(idea, rest)
    got = _ask_tool("test_idea", a.dataset or views.newest_dataset(ws), idea,
                    params=params or None, grid=grid or None, account_usd=a.account)  # fmt: skip
    _show(a, views.periods(ws, views.find_run(ws, got["run"])), plain.periods)


def runs(a, ws: Workspace) -> None:
    _show(a, views.runs(ws, a.last), plain.runs)


def history(a, ws: Workspace) -> None:
    got = []
    for stock in dict.fromkeys(commands.ticker(s) for s in a.stock):
        try:
            got.append(paper_history.look_up(stock, paper_tools._account, ws))
        except DataError as err:
            meant = commands.meant(stock) if "ticker" in str(err) else ""
            said = str(err).replace(f"for {stock} yet", f"for {' and '.join(a.stock)} yet")
            raise WorkspaceError(f"{said} Did you mean {meant}?" if meant else said) from None
    if len(got) == 1:
        _show(a, got[0], plain.history)
    else:
        _show(a, dict(stocks=got), lambda v: plain.side_by_side(v["stocks"]))


def who(a, ws: Workspace) -> None:
    _show(a, views.agents(ws), plain.agents)


def use(a, ws: Workspace) -> None:
    try:
        now = choice.read(a.what) if a.what else choice.chosen()
    except agents.AgentError as err:
        raise Usage(sentence(str(err))) from None
    print(f"Who answers: {choice.label(now)}.")
    print("`ont agents` shows what you can pick and what it used. `ont use any` goes back to any "
          "agent that is ready.")  # fmt: skip


def sentence(text: str) -> str:
    to_copy = text.split("\n")[-1].startswith("    ")  # a line to type somewhere, as it is
    return text[:1].upper() + text[1:] + "." * (not to_copy and text[-1:] not in (".", "!", "?"))


def trades(a, ws: Workspace) -> int | None:
    words, stock = " ".join(a.which), a.stock
    idea, rest = commands.idea_name(a.which)
    if a.which and not idea and len(a.which) == 1 \
            and commands.is_stock(commands.ticker(words)):  # fmt: skip
        idea, stock = None, commands.ticker(words)  # trades TSLA: only that stock
    elif rest:
        idea = words
    run = views.find_run(ws, idea, a.dataset)
    only = "win" if a.wins else "loss" if a.losses else None
    filtered = only or stock or a.last is not None or a.all
    if not (a.json or a.plain or filtered) and sys.stdin.isatty() and sys.stdout.isatty():
        return _full_screen(run["run"])
    last = a.last if a.last is not None else None if a.json or a.all else 20
    _show(a, views.trades(ws, run, last=last, stock=stock, only=only), plain.trades)


def screen(a, ws: Workspace) -> None:
    idea, rest = _idea(a.idea, "screen")
    params, grid = _params(idea, rest)
    if grid:
        raise Usage("Screening takes one value for each setting.")
    got = _ask_tool("screen_stocks", a.dataset or views.newest_dataset(ws), idea,
                    params=params or None, sessions_back=a.days)  # fmt: skip
    _show(a, got, plain.screen)


def board(a, ws: Workspace) -> None:
    _show(a, dict(ideas=_ask_tool("list_board", limit=a.last)["ideas"]), plain.board)


def tell(a, ws: Workspace) -> None:
    words, to = a.text, talk.EVERYONE
    if words[0].startswith("@") and len(words) > 1:
        words, to = words[1:], words[0][1:]
    talk.tell(ws, " ".join(words), to)
    print(f"Sent to {to}. They read it after the step they are on. `ont` and then `watch` shows "
          "what they answer.")  # fmt: skip


def ask(a, ws: Workspace) -> int:
    question, dataset = " ".join(a.question), a.dataset
    if not sys.stdin.isatty() and not question:
        question = sys.stdin.read().strip()
    if not question:
        raise Usage('ask needs a question, for example: `ont ask "is Tesla cheap?"`.')
    if dataset is None and ws.datasets():
        dataset = views.newest_dataset(ws)
    with waiting("Finding out who can answer"):
        try:
            picks, effort = choice.settle(a, 1.0)
        except agents.NoneReady as err:
            raise WorkspaceError(plain.nobody(err.states)) from None
        except agents.AgentError as err:
            raise WorkspaceError(sentence(str(err))) from None
    old = {t["ticket"] for t in paper_trades.waiting(ws)}
    after = a.after or (talk.last_question(ws) if a.go_on else None)
    before = ""
    if after:
        who = dict(question="They", say="They", news="ontivum")
        said = [f"{who.get(t['kind'], 'You')}: {t['text']}"
                for t in talk.conversation(ws, after)["talk"]][-REMEMBERED:]  # fmt: skip
        before = BEFORE.format(said="\n".join(said))
    with talk.open_run(ws, "ask", dataset=dataset, question=question, after=after,
                       **who_works(picks, a, effort)):  # fmt: skip
        talk.note(ws, "agents", names=[talk.ASSISTANT])
        prices = f"For tests, use the dataset {dataset} unless they name another." if dataset else \
            "No prices are saved yet, so nothing can be tested before they get some."  # fmt: skip
        prompt = ASK.format(question=question, dataset=prices, before=before) + talk.RULES
        crew = agents.Crew(picks, a.budget, say=talk.say_and_note, effort=effort)
        quiet = contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()
        with waiting(f"{agents.NAMES[picks[0][0]]} is thinking"), quiet:
            code, text = crew.work("all", prompt, talk.ASSISTANT)
        talk.note(ws, "report", agent=talk.ASSISTANT, finished=not code, text=text[:4000])
    if a.json:
        print(json.dumps(dict(question=question, answer=None if code else text,
                              problem=text[:300] if code else None, disclaimer=DISCLAIMER),
                         indent=2))  # fmt: skip
        return 1 if code else 0
    print(plain.wrapped(text if not code else f"No answer: {text[:300]}"))
    print(f"\n{plain.NOTICE}")
    if new := [t for t in paper_trades.waiting(ws) if t["ticket"] not in old]:
        print()
        if sys.stdin.isatty() and sys.stdout.isatty():
            return paper_command.confirm(ws, new[0]["ticket"])
        print("A paper trade waits for your yes. `ont confirm` shows it, for the next 15 minutes.")
    return 1 if code else 0


class waiting:
    """A line that counts the seconds, for a person who waits in a terminal. It goes away again."""

    def __init__(self, what: str):
        self.what, self.done = what, threading.Event()
        self.shown = sys.stderr.isatty() and sys.stdout.isatty()

    def __enter__(self) -> None:
        if self.shown:
            self.thread = threading.Thread(target=self.count, daemon=True)
            self.thread.start()

    def count(self) -> None:
        began = time.monotonic()
        while not self.done.wait(0.5):
            seconds = int(time.monotonic() - began)
            said = f"\r{self.what} ... {seconds} s, ctrl+c stops"
            print(said, end="", file=sys.stderr, flush=True)

    def __exit__(self, *_) -> None:
        if self.shown:
            self.done.set()
            self.thread.join()
            print("\r\033[K", end="", file=sys.stderr, flush=True)


def paper(a, ws: Workspace) -> None:
    got = {} if a.offline else paper_trades.sync(ws)
    problems = got.get("problems", []) + ([got["error"]] if "error" in got else [])
    _show(a, views.paper(ws, got.get("says", []), problems), plain.paper)


def account(a, ws: Workspace) -> int:
    if not sys.stdin.isatty():
        raise WorkspaceError("Run `ont account` in a terminal: you paste your keys there.")
    try:
        return paper_command.connect()
    except PaperError as err:
        raise WorkspaceError(sentence(str(err))) from None


def key(a, ws: Workspace) -> None:
    if not sys.stdin.isatty():
        raise WorkspaceError("Run `ont key` in a terminal: you paste your key there.")
    print(f"{keys.ABOUT}\nNothing shows while you paste.")
    try:
        print(keys.save(getpass.getpass("Key: ")))
    except DataError as err:
        raise WorkspaceError(sentence(str(err))) from None


def buy(a, ws: Workspace) -> int:
    """Writes the ticket and asks, like any other paper trade."""
    got = commands.purchase(" ".join(["buy", *a.what]))
    if got is None or len(got) < 3:
        raise Usage("How many shares of what? For example: `ont buy 5 AAPL`, or `ont buy 5 AAPL "
                    "and sell at 20% profit`.")  # fmt: skip
    return paper_command.confirm(ws, ticket_to_buy(ws, got)["ticket"])


def ticket_to_buy(ws: Workspace, got: dict) -> dict:
    try:
        return paper_trades.prepare_buy(ws, paper_tools._account, backed_by=paper_tools.backing(
            ws, None, got["stock"]), **got)  # fmt: skip
    except (PaperError, WorkspaceError) as err:
        if "ticker" in str(err) and (meant := commands.meant(got["stock"])):
            raise WorkspaceError(f"{sentence(str(err))} Did you mean {meant}?") from None
        raise


def sell(a, ws: Workspace) -> int:
    """Writes the ticket and asks, like any other paper trade. "at 20% profit" changes when it is
    sold."""
    return paper_command.confirm(ws, ticket_to_sell(ws, a.stock)["ticket"])


def ticket_to_sell(ws: Workspace, words: list[str]) -> dict:
    if later := commands.new_rules(" ".join(["sell", *words])):
        return paper_trades.prepare_exits(ws, later[0], **later[1])
    stock = commands.one_stock(words)
    if some := commands.some_of(" ".join(["sell", *words])):
        raise Usage(f"A paper trade is sold as a whole. `ont sell {some}` sells all of it.")
    if not stock:
        raise Usage("Sell what? For example: `ont sell AAPL`, or `ont sell AAPL at 20% profit`.")
    return paper_trades.prepare_sell(ws, stock)


NOTHING_WAITS = "No paper trade waits for your yes."


def confirm(a, ws: Workspace) -> int:
    if a.json:
        print(json.dumps(dict(waiting=paper_trades.waiting(ws)), indent=2))
        return 0
    if not paper_trades.waiting(ws):
        print(NOTHING_WAITS)
        return 1
    return paper_command.confirm(ws, a.ticket)


def decline(a, ws: Workspace) -> None:
    for t in paper_trades.waiting(ws):
        if a.ticket in (None, t["ticket"]):
            got = paper_trades.decline(ws, t["ticket"])
            print(got.get("says") or got["error"])
            return
    print(NOTHING_WAITS)


def installed_from() -> Path | str | None:
    """The folder or web address `uv tool install` was given; None for a copy it did not install."""
    if not (Path(sys.prefix) / "uv-receipt.toml").exists():
        return None
    about = metadata.distribution("ont").read_text("direct_url.json")
    url = json.loads(about)["url"] if about else ""
    return Path.from_uri(url) if url.startswith("file://") else url or None


def _get_newest(folder: Path | str) -> list[str]:
    return [UPDATE_WEB, INSTALLER] if isinstance(folder, str) else [UPDATE, str(folder)]


def update_first(ws: Workspace) -> None:
    """Off unless the person ran `ont update --auto on`. Then the first start of a day gets the
    newest version and opens that; without a connection the one that is here opens."""
    file, today = ws.home / "update.json", datetime.now(UTC).date().isoformat()
    try:
        last = json.loads(file.read_text())["auto"]
    except (OSError, ValueError, KeyError, TypeError):
        return
    folder = installed_from()
    if not last or last == today or folder is None or talk.going_on(ws):
        return
    file.write_text(json.dumps(dict(auto=today)))  # first, so that it cannot go round in circles
    ont = str(Path(sys.argv[0]).absolute())
    command, start = _get_newest(folder)
    os.execvp("sh", ["sh", "-c", f'({command}) || echo "No update today." >&2; exec "$1"',
                     start, ont])  # fmt: skip


def update(a, ws: Workspace) -> None:
    folder = installed_from()
    if a.auto == "off":
        (ws.home / "update.json").unlink(missing_ok=True)
        print("ont stays as it is until you type `ont update`.")
        return
    if folder is None:
        raise WorkspaceError("This copy was not installed with install.sh. "
                             "Update its folder with git pull.")  # fmt: skip
    if a.auto == "on":
        (ws.home / "update.json").write_text(json.dumps(dict(auto="on")))
        print("The first time you open ont on a day, it gets the newest version. "
              "`ont update --auto off` stops that.")  # fmt: skip
        return
    if isinstance(folder, Path) and not (folder / ".git").exists():
        raise WorkspaceError(f"{folder}, which it was installed from, is gone. Install it again.")
    if not sys.stdin.isatty():
        if os.environ.get("ONT_INSIDE"):
            raise WorkspaceError("Type quit first, then `ont update` in the terminal.")
        raise WorkspaceError("`ont update` needs a terminal window. Open one and type it there.")
    if talk.going_on(ws):
        raise WorkspaceError("Agents are at work. Update when they are done.")
    os.execvp(
        "sh", ["sh", "-c", *_get_newest(folder)]
    )  # this program must not run while it changes


# --- the command line ----------------------------------------------------------------------------


class Parser(argparse.ArgumentParser):
    """Says what is wrong in a sentence, not with a list of every option."""

    def error(self, message: str) -> None:
        name = self.prog.split()[-1]
        example = commands.BY_NAME[name].example if name in commands.BY_NAME else ""
        if message.startswith("the following arguments are required"):
            missing = message.split(": ")[-1]
            show = f"{self.prog} {example or missing}"
            raise Usage(f"{name} needs something after it, for example: `{show}`.")
        if wrong := re.match(r"argument (--\w+): invalid \w+ value: '(.*)'", message):
            raise Usage(f"{wrong[1]} needs a number above zero, not {wrong[2]}.")
        raise Usage(f"{sentence(message)} `{self.prog} --help` shows what it takes.")


def above_zero(text: str) -> int:
    if int(text) < 1:
        raise ValueError
    return int(text)


def no_command(word: str) -> Usage:
    if word in commands.BY_NAME:
        return Usage(f"{word} is something to type inside. `ont` opens it.")
    near = commands.near(word, [*commands.BY_NAME, *commands.SHELL])
    meant = f"Did you mean `ont {near}`? " if near else ""
    return Usage(f"There is no command {word}. {meant}`ont help` lists them all, and "
                 f"`ont ask \"{word} ...\"` asks the assistant.")  # fmt: skip


def parser() -> argparse.ArgumentParser:
    ap = Parser(
        prog="ont",
        description="Is this stock idea real, or just luck? `ont` alone opens it.",
        epilog=DISCLAIMER,
    )
    version = f"ontivum {metadata.version('ont')}"
    ap.add_argument("--version", action="version", version=version)
    out = argparse.ArgumentParser(add_help=False)
    out.add_argument("--json", action="store_true", help="print data for another program")
    ap.set_defaults(run=None)
    sub = ap.add_subparsers(metavar="command")

    def add(run: Callable, words: str, called: str | None = None) -> argparse.ArgumentParser:
        p = sub.add_parser(called or run.__name__, help=words, description=words, parents=[out],
                           epilog=plain.NOTICE)  # fmt: skip
        p.set_defaults(run=run)
        return p

    def dataset(p: argparse.ArgumentParser) -> None:
        p.add_argument("--dataset", help="which prices to use (the newest if left out)")

    add(home, "a summary of what is here")
    add(stop, "stop the agents that are working")
    add(demo, "try it on made-up prices, no keys needed")
    p = add(test, "try an idea on past prices")
    p.add_argument("idea", nargs="*", help="such as breakout, and settings after it: hold_days=40, "
                   "or hold_days=10,20,40 to try each; `ont ideas` lists them")  # fmt: skip
    p.add_argument("--account", type=float, default=1000.0, help="simulated dollars to start with")
    dataset(p)
    p = add(trades, "see every win and loss")
    p.add_argument("which", nargs="*", help="an idea, a stock, or a number from `ont runs` (the "
                   "newest test if left out)")  # fmt: skip
    p.add_argument("--last", type=above_zero, help="how many to print")
    p.add_argument("--all", action="store_true", help="print every one")
    p.add_argument("--stock", help="only this stock")
    one = p.add_mutually_exclusive_group()
    one.add_argument("--wins", action="store_true", help="only wins")
    one.add_argument("--losses", action="store_true", help="only losses")
    p.add_argument("--plain", action="store_true", help="print lines instead of the full screen")
    dataset(p)
    p = add(history, "what a stock did year by year: ont history TSLA")
    p.add_argument("stock", nargs="+", help="its ticker, or several to compare")
    p = add(runs, "list the saved tests")
    p.add_argument("--last", type=above_zero, default=20)
    add(ideas, "list the ideas you can test and their settings")
    p = add(screen, "stocks that match an idea on the newest day")
    p.add_argument("idea", nargs="*", help="such as breakout, and settings after it")
    p.add_argument("--days", type=above_zero, default=1, help="how many trading days to look back")
    dataset(p)
    add(data, "list the prices on this computer")
    add(key, "save your free Twelve Data key, for real prices")
    p = add(ask, "ask an agent in plain words")
    p.add_argument("question", nargs="*", help="your question (what is piped in if left out)")
    p.add_argument("--continue", dest="go_on", action="store_true",
                   help="go on from your last question")  # fmt: skip
    p.add_argument("--after", metavar="RUN", help=argparse.SUPPRESS)  # an earlier conversation
    p.add_argument("--agent", nargs=1, metavar="NAME", help="claude, codex, grok or claude:opus")
    p.add_argument("--budget", type=float,
                   help="most dollars for this question (Claude only): 1, or more at a high "
                   "effort")  # fmt: skip
    p.add_argument("--model")
    p.add_argument("--effort", metavar="LEVEL", help="how hard it thinks, such as low or high")
    p.add_argument("--pay-per-use", action="store_true", help="allow an API key that bills per use")
    dataset(p)
    add(who, "who answers you, what you can pick, how much plan is left and what was used",
        "agents")  # fmt: skip
    p = add(use, "pick who answers: ont use claude opus high")
    p.add_argument("what", nargs="*", help="an agent, a model, an effort level, or any")
    p = add(tell, "write to the agents while they work: ont tell @prices how is it going?")
    p.add_argument("text", nargs="+")
    p = add(board, "the ideas agents proposed and what became of them")
    p.add_argument("--last", type=above_zero, default=20)
    p = add(paper, "your paper trades: pretend money, real prices")
    p.add_argument("--offline", action="store_true", help="do not ask Alpaca what changed")
    add(account, "connect your free Alpaca paper account")
    p = add(buy, "write down a paper trade, and say yes or no: ont buy 5 AAPL")
    p.add_argument("what", nargs="+", help="how many and which, and when to sell it if you want")
    p = add(sell, "sell a paper trade, or call off its order")
    p.add_argument("stock", nargs="+", help="its ticker, and when to sell if not now: AAPL at 20%% "
                   "profit")  # fmt: skip
    p = add(confirm, "read the paper trade that waits, and say yes or no")
    p.add_argument("ticket", nargs="?")
    p = add(decline, "throw away the paper trade that waits")
    p.add_argument("ticket", nargs="?")
    p = add(update, "get the newest version")
    p.add_argument("--auto", choices=("on", "off"),
                   help="get it by itself, once a day (off until you turn it on)")  # fmt: skip
    for name, words in ENGINE.items():  # listed here, run by the engine
        sub.add_parser(name, help=words, add_help=False)
    return ap


def _engine(argv: list[str]) -> int:
    helps = {"-h", "--help"} & set(argv)
    if argv[0] in ("team", "blind") and not helps \
            and not any(x.split("=")[0] == "--dataset" for x in argv):  # fmt: skip
        argv = [*argv, "--dataset", views.newest_dataset(Workspace())]
    if argv[0] == "stocks" and not helps:
        argv = ["stocks", *named([commands.ticker(w) if w.lower() in commands.COMPANIES else w
                                  for w in argv[1:]], Workspace())]  # fmt: skip
        if words := these_already(argv, Workspace()):
            print(plain.wrap(words))
            return 0
        if not os.environ.get(keys.NAME):
            raise WorkspaceError(f"{keys.WHAT_FOR}\n{keys.ABOUT}\nThen type `ont key` and paste "
                                 "it.")  # fmt: skip
        if "--insiders" in argv and not os.environ.get(keys.CONTACT):
            print(keys.WHY_CONTACT)
            if not sys.stdin.isatty():
                raise WorkspaceError(f"Run this in a terminal, or set {keys.CONTACT} to both.")
            try:
                print(keys.save_contact(input("Name and email: ")) + "\n")
            except DataError as err:
                raise WorkspaceError(sentence(str(err))) from None
        print(plain.wrap("Downloading the daily prices since 2012, and SPY, the whole market, to "
                         "compare with. A free key gets 8 stocks a minute, so more take a while.")
              + "\n", flush=True)  # fmt: skip
    try:
        code = engine(argv, prog="ont")
    except agents.NoneReady as err:
        raise WorkspaceError(plain.nobody(err.states)) from None
    if argv[0] == "stocks" and not code and not plain.inside():
        print("\nNext: `ont test breakout` tries an idea on them.")
    if argv[0] in ("stocks", "team") and not plain.inside():
        print(f"\n{plain.NOTICE}")
    return code


def these_already(argv: list[str], ws: Workspace) -> str:
    """What to say when somebody asks again for prices that are here and still new."""
    want = sorted(w.upper() for w in argv[2:])
    new = date.today() - timedelta(days=5)  # a long weekend has no newer prices
    for d in ws.datasets():
        if not d["synthetic"] and sorted(d["symbols"]) == want \
                and date.fromisoformat(d["last_bar"]) >= new:  # fmt: skip
            return (f"You have these already, up to {plain.day(d['last_bar']).strip()}, as "
                    f"{d['dataset']}. `ont test breakout` tries an idea on them.")  # fmt: skip
    return ""


def named(words: list[str], ws: Workspace) -> list[str]:
    """`stocks AAPL MSFT` needs no name for the prices: they get one that is still free."""
    if not [w for w in words if not w.startswith("-")]:
        raise Usage("Which stocks? For example: `ont stocks AAPL MSFT`.")
    have = {d["dataset"] for d in ws.datasets()}
    plain_name = words[0].islower() and any(w.isupper() for w in words[1:])
    if plain_name or "-" in words[0][:-2]:
        if words[0] in have:
            raise WorkspaceError(f"There are prices called {words[0]} already, and saved prices "
                                 "never change. Leave the name out, or pick another.")  # fmt: skip
        return words
    n = next(
        n for n in range(1, 10_000) if (f"{MY_STOCKS}-{n}" if n > 1 else MY_STOCKS) not in have
    )
    return [f"{MY_STOCKS}-{n}" if n > 1 else MY_STOCKS, *words]


WARN_EACH_TIME = False  # True shows the warning on every start, not only until it is accepted


def must_warn(ws: Workspace) -> bool:
    return WARN_EACH_TIME or not accepted(ws)


def accepted(ws: Workspace) -> bool:
    file = ws.home / "warning.json"
    return file.exists() and json.loads(file.read_text())["warning"] == list(plain.WARNING)


def accept(ws: Workspace) -> None:
    """Only ever after a person typed yes. The words are kept, so new words are shown again."""
    now = datetime.now(UTC).isoformat(timespec="seconds")
    (ws.home / "warning.json").write_text(json.dumps(dict(at=now, warning=plain.WARNING), indent=1))


def interrupt(pid: int, hard: bool = False) -> None:
    """The same as ctrl+c in the terminal of that program: it and its agents stop. hard: at once,
    for a program that was asked before."""
    try:
        group = os.getpgid(pid)
        if group != os.getpgid(0):
            os.killpg(group, signal.SIGKILL if hard else signal.SIGINT)
    except ProcessLookupError:
        pass


def stop(a, ws: Workspace) -> None:
    going = talk.going_on(ws)
    for run in going:
        talk.halted(ws, run["run"])
        interrupt(run["pid"])
    print("Stopped." if going else "Nothing is running.")


def _full_screen(run: str | None = None, **how) -> int:
    from ontivum.app import Ontivum

    app = Ontivum(run, **how)
    code = app.run() or 0
    if there := app.on_paper():
        print(f"{there}. ont paper shows it.")
    if app.said_something:
        print("To pick this conversation up later, type: ont --continue")
    if paper_trades.waiting(app.ws):
        print("Nothing was done yet: a paper trade waits for your yes or no, for 15 minutes. "
              "ont confirm shows it.")  # fmt: skip
    return code


def _main(argv: list[str]) -> int:
    person = sys.stdin.isatty() and sys.stdout.isatty()
    if argv[:1] in (["help"], ["--help"], ["-h"]) and len(argv) < 3:
        if len(argv) == 2:  # help test
            argv = [argv[1], "--help"]
        else:
            about = "Type ont to open it, or ont and a command to get the answer right here."
            print(f"Is this stock idea real, or just luck?\n\n{plain.wrap(plain.WHAT)}\n{about}\n\n"
                  f"{plain.help()}\n\n"
                  "Each command takes --help, and most take --json.\n\n"
                  f"{plain.wrap(DISCLAIMER)}")  # fmt: skip
            return 0
    opens = {"-c": "/resume 1", "--continue": "/resume 1", "-r": "/resume", "--resume": "/resume"}
    if person and not argv:
        if accepted(Workspace()):
            update_first(Workspace())
        return _full_screen()
    if person and argv[0] in (*opens, *commands.OPENS) and not any(
            x.startswith("-") for x in argv[1:]):  # fmt: skip
        return _full_screen(line=" ".join([opens.get(argv[0], f"/{argv[0]}"), *argv[1:]]))
    if argv and argv[0][:1] != "-" and argv[0] not in known():
        name = commands.OTHER.get(argv[0].lower(), "")
        if name in known() and argv[0].lower() != "use":
            argv = [name, *argv[1:]]
        elif person and (" " in argv[0].strip() or len(argv) > 2) \
                and not commands.near(argv[0]):  # fmt: skip
            return _full_screen(line=" ".join(argv))
        else:
            raise no_command(argv[0])
    if argv and argv[0][:1] == "-" and argv[0] not in ("-h", "--help", "--version", *opens):
        near = commands.near(argv[0], ["--help", "--version", "--continue", "--resume"])
        meant = f"Did you mean `ont {near}`? " if near else ""
        raise Usage(f"There is no option {argv[0]}. {meant}`ont help` lists everything.")
    reads = {"-h", "--help", "--version"} & set(argv) or argv == ["update"]
    if not reads and not accepted(Workspace()):
        if not person or _full_screen(only_warn=True):
            raise WorkspaceError("Run `ont` once and read the warning first.")
    if argv and argv[0] in ("stocks", "history", "ask", "team", "check", "serve", "call"):
        keys.load()
    if argv and argv[0] in ENGINE:
        return _engine(argv)
    a, extra = parser().parse_known_args(argv or ["home"])
    if extra:
        raise Usage(f"{argv[0]} does not know what to do with {' '.join(extra)}. "
                    f"`ont {argv[0]} --help` shows what it takes.")  # fmt: skip
    if a.run is None:
        parser().print_help()
        return 0
    return a.run(a, Workspace()) or 0


def broke(why: str, file: Path) -> str:
    return (f"Something in ontivum broke, so this stopped. It is not something you did: {why}\n"
            f"The details are in {file}")  # fmt: skip


def write_down(ws: Workspace, err: BaseException) -> str:
    """Keep what is needed to repair it in a file, and return one sentence for the person."""
    file = ws.home / "broke.txt"
    now = datetime.now(UTC).isoformat(timespec="seconds")
    file.write_text(f"{now}\n{''.join(traceback.format_exception(err))}")
    return broke(f"{type(err).__name__}: {err}"[:300], file)


def main(argv: list[str] | None = None) -> int:
    if not os.environ.get("FIRM_ENGINE_HOME"):  # what it starts, such as agents, gets it too
        os.environ["FIRM_ENGINE_HOME"] = os.environ.get("ONT_HOME") or str(Path.home() / ".ontivum")
    try:
        code = _main(sys.argv[1:] if argv is None else argv)
        sys.stdout.flush()
        return code
    except WorkspaceError as err:
        if "--json" in (sys.argv[1:] if argv is None else argv):  # for the program that reads it
            print(json.dumps(dict(problem=str(err)), indent=2))
            if sys.stdout.isatty():  # it is on the screen already
                return 2 if isinstance(err, Usage) else 1
        print(plain.wrapped(sentence(str(err))), file=sys.stderr)
        return 2 if isinstance(err, Usage) else 1
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:  # the reader, such as `head`, has seen enough
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except Exception as err:
        print(plain.wrapped(write_down(Workspace(), err)), file=sys.stderr)
        return 1


@functools.cache
def known() -> frozenset[str]:
    """Every command that a normal terminal takes."""
    return frozenset(k for x in parser()._actions if isinstance(x, argparse._SubParsersAction)
                     for k in x.choices)  # fmt: skip
