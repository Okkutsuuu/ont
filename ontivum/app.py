"""The full-screen look: one box to talk to, the trades, one trade, and the agents at work.

It draws what ontivum/views.py and agent/talk.py return. Everything typed runs as its own `ont ...`
process, so whatever works here works in a normal terminal too. The same keys mean the same thing on
every screen: letters go into the box, the arrows move what is behind it, esc goes back, ctrl+c
stops what is running and pressed twice leaves.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Center, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import DataTable, Input, Static, TextArea

from agent import agents as all_agents
from agent import blind, choice, talk
from agent.board import board
from agent.public_data import DataError
from agent.workspace import Dataset, Workspace, WorkspaceError, append_line
from ontivum import commands, keys, plain, views
from ontivum.art import BLUE, LABEL, NORMAL, RED, RULE, WHITE
from ontivum.charts import Growth, Horizon, Prices, Side, Sky, Strip
from ontivum.cli import (
    accept,
    broke,
    interrupt,
    must_warn,
    sentence,
    setting,
    ticket_to_buy,
    ticket_to_sell,
    write_down,
)
from ontivum.parts import (
    Ask,
    Box,
    Drawn,
    Foot,
    Head,
    Line,
    Page,
    Rows,
    clock,
    marked,
    sides,
    sized,
    spoken,
    took,
    wrapped,
)
from ontivum.plain import here
from paper import __main__ as paper_command
from paper import trades as paper_trades
from paper.broker import PaperAccount, PaperError

LEFT = 34
TWICE_S = 2.0  # ctrl+c within this time after another one leaves
KEPT = 500  # lines of what was typed that are remembered
START = (("demo", "Try it on made-up prices"), ("history", "Look up what a stock did"),
         ("stocks", "Get real prices"), ("paper", "Practise with pretend money"),
         ("agents", "Pick the AI that answers"), ("help", "See everything it can do"))  # fmt: skip
HINTS = (("test", "Try an idea on past prices"), ("trades", "See every win and loss"),
         ("history", "Look up what a stock did"), ("paper", "Practise with pretend money"),
         ("team", "Agents look for ideas"),
         ("agents", "Pick who answers, see usage"))  # fmt: skip
TALKING = """With an AI you can also just say what you want:

  is it smart to buy after a crash?
  how did Tesla do over the years?
  buy 5 shares of AAPL on paper, sell at 20% profit      it asks you first, always
  @prices how is it going?                               to one agent, while a team works

Any language works, such as: ¿es buena idea comprar cuando baja mucho?"""
KEYS = """  esc          clears the box, stops an answer, or goes back
  ctrl+c       stops what is running; twice leaves
  up, down     what you typed before, or the next row
  ctrl+r       search in what you typed before
  tab          finishes a command, or changes the view
  page down    reads on
  ?            the most used keys, over an empty box

  ctrl+j       a new line; a \\ before enter does the same
  ctrl+a, e    to the start or the end of the line
  alt+b, f     a word back or on
  ctrl+w       takes the last word away
  ctrl+u, k    takes away what is before or after the cursor
  ctrl+y       puts that back"""
USED_UP = "is used up"  # how agent/agents.py says it
STARTERS = "AAPL MSFT NVDA AMZN TSLA KO F"  # known, old enough, and downloaded within a minute
BUSY = {
    "demo": "making up prices and testing two ideas on them", "test": "testing it on past prices",
    "screen": "looking for matches", "stocks": "downloading prices",
    "history": "looking up its price", "update": "getting the newest version",
}  # fmt: skip
DOING = {
    "about": "reading how the tools work", "list_ideas": "reading which ideas it can test",
    "list_runs": "reading the saved tests", "get_run": "reading a saved test",
    "list_datasets": "looking at the prices", "list_series": "looking at the saved numbers",
    "list_sources": "looking for public numbers", "list_board": "looking at earlier ideas",
    "fetch_series": "downloading public numbers", "fetch_dataset": "downloading prices",
    "company_facts": "reading company figures", "insider_purchases": "reading insider buys",
    "get_picture": "looking at a satellite picture", "record_reading": "writing down a reading",
    "propose_idea": "putting an idea on the board", "run_proposal": "testing an idea",
    "test_idea": "testing an idea", "decide_idea": "deciding on an idea",
    "what_the_tests_say": "reading what the tests say", "paper_account": "looking at your account",
    "list_paper_trades": "looking at your paper trades",
    "prepare_paper_buy": "writing down a paper trade",
    "prepare_paper_exit": "writing down a new exit rule",
    "prepare_paper_sell": "writing down a sale", "screen_stocks": "looking for matches",
    "check_tracked": "checking a tracked idea", "price_history": "looking up past prices",
}  # fmt: skip
SPIN = ("●  ", " ● ", "  ●", " ● ")
HOW_TO_PAPER = """No paper trades yet. This is practice: pretend money, real prices.

{first}
{n}. Type what to buy, such as: buy 5 AAPL and sell at 20% profit
{m}. Read the ticket that comes up, and type yes or no."""
CONNECT = "1. Type account and connect your free Alpaca paper account."
THERE = "Your Alpaca paper account is connected."


def background(fn):
    """A method that runs next to the screen. Unlike Textual's own workers it never holds up
    leaving: what it was waiting for is of no use to a person who quit."""

    def run(self, args: tuple) -> None:
        try:
            fn(self, *args)
        except Exception as err:
            tell_app(self.app, self.app._handle_exception, err)

    @functools.wraps(fn)
    def start(self, *args) -> None:
        threading.Thread(target=run, args=(self, args), daemon=True).start()

    return start


def tell_app(app: App, fn, *args) -> None:
    """Have the screen do something, from `background`. Nothing happens when it is gone."""
    with contextlib.suppress(RuntimeError):  # its event loop is closed
        app.call_later(fn, *args)


def busy(what: str, seconds: float, stops: str = "ctrl+c stops it") -> Text:
    """The line under something that is still going on: that it moves, and for how long."""
    at = SPIN[int(time.monotonic() * 2) % len(SPIN)]
    return Text.assemble((at, BLUE), f" {what} ... {took(seconds)}  ", (stops, LABEL), style=LABEL)


# --- first the warning, then home ----------------------------------------------------------------


class Warn(Screen[bool]):
    """The warning before anything else. Only a typed yes goes on."""

    BINDINGS = [Binding("escape", "leave", show=False)]
    ONLY_YES = "Type the word yes and press enter, or press esc to leave."

    def compose(self) -> ComposeResult:
        _, first, middle, last, ask = plain.WARNING
        yield Horizon()
        with VerticalScroll(id="warning", can_focus=False):
            for words, style in ((first, WHITE), (middle, NORMAL), (last, WHITE), (ask, NORMAL)):
                with Center():
                    yield Static(Text(words, style), classes="words")
        with Center():
            yield Box("", bare=True)
        yield Static(id="quit")

    def on_mount(self) -> None:
        self.query_one(Line).focus()
        self.query_one(Box).aside("type yes, then enter")

    def on_resize(self) -> None:
        self.set_class(self.size.height < 25, "low")
        self.set_class(self.size.height < 16, "tiny")
        self.call_after_refresh(self.keys)

    def keys(self) -> None:
        more = self.query_one("#warning").max_scroll_y > 0
        self.query_one("#quit", Static).update(Text.assemble(
            ("esc", WHITE), " leaves   ", *((("page down", WHITE), " reads on") if more else ()),
            style=LABEL))  # fmt: skip

    def go_page(self, step: int) -> None:
        part = self.query_one("#warning")
        part.scroll_relative(y=step * max(1, part.size.height - 1), animate=False)

    def go_rows(self, step: int) -> bool:
        self.query_one("#warning").scroll_relative(y=step, animate=False)
        return True

    def go_open(self) -> None:
        self.query_one(Box).say(self.ONLY_YES, WHITE)

    @on(Box.Typed)
    def typed(self, event: Box.Typed) -> None:
        event.stop()
        if event.text.lower().strip(" .!\"'") == "yes":
            self.dismiss(True)
        elif event.text.lower() in ("no", "n", "quit", "exit", "q"):
            self.dismiss(False)
        else:
            self.go_open()

    def action_leave(self) -> None:
        self.dismiss(False)


def note(what: str, word: str, to: str = "") -> Text:
    """One line that leads somewhere: what is the matter, and what to type."""
    return Text.assemble((what.rstrip("."), NORMAL), (". Type ", LABEL), (word, WHITE), (to, LABEL),
                         no_wrap=True, overflow="ellipsis")  # fmt: skip


def shortened(text: str, room: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= room else text[: room - 1].rstrip() + "…"


class Home(Page):
    picked = -1  # which of the hints tab or the down arrow is on; -1: none

    def compose(self) -> ComposeResult:
        yield Sky()
        yield Static(Text.assemble(("ontivum", WHITE), "  Is this stock idea real, or just luck?",
                                   no_wrap=True), id="name")  # fmt: skip
        with Center(), Vertical(id="desk"):
            yield Box(under=True)
            yield Static(id="hints")
            yield Static(id="state")
        yield Foot(("/", "commands"), ("?", "shortcuts"), short=False)

    def on_mount(self) -> None:
        super().on_mount()
        self.look()

    def on_resize(self) -> None:
        super().on_resize()
        self.look()

    def make_room(self, menu: bool) -> None:
        """The menu opens where the hints are, so nothing else moves."""
        for part in ("#hints", "#state"):
            self.query_one(part).display = not menu

    def look(self) -> None:
        ws, wide = self.app.ws, self.size.width >= 80
        try:
            newest = views.newest_dataset(ws)
            about = next(d for d in ws.datasets() if d["dataset"] == newest)
            aside = f"test prices: {newest}, {'made up' if about['synthetic'] else 'real'}"
        except WorkspaceError:
            newest, aside = None, "no prices to test on yet"
        self.box.aside(aside)
        self.hints, rows = HINTS if newest else START, []
        across = 2 if wide else 1
        for i in range(0, len(self.hints), across):
            row = Text(no_wrap=True, overflow="ellipsis")
            for at, (word, what) in enumerate(self.hints[i : i + across], i):
                on_it = at == self.picked
                row.append("› " if on_it else "  ", BLUE).append(f"{word:9}", WHITE)
                row.append(f"{what:28}", WHITE if on_it else LABEL)
            row.rstrip()
            rows.append(row)
        self.query_one("#hints", Static).update(Text("\n").join(rows))
        news = self.news()
        if (
            not self.has_class("low")
            and (paper := self.app.on_paper())
            and not self.app.paper_unread
        ):
            news.append(note(paper, "paper", " to see it"))
        self.query_one("#state", Static).update(Text("\n").join(news))

    def news(self) -> list[Text]:
        """What waits for the person; one line, so home stays quiet."""
        app = self.app
        if elsewhere := app.elsewhere():
            return [elsewhere]
        if app.about_agents and not any(r["ready"] for r in app.about_agents.values()):
            out = next((r for r in app.about_agents.values() if r["signed_in"] is False), None)
            if out:
                return [note(f"{out['name']} is not signed in", out["sign_in_with"],
                             " in another window")]  # fmt: skip
            return [note("No AI is ready yet, so questions get no answer", "agents",
                         " to see why")]  # fmt: skip
        room = max(16, min(82, self.app.size.width - 4) - 44)
        old = talk.conversations(app.ws)
        if app.chat is None and old:
            asked = shortened(old[0]["began"], room)
            return [note(f"Last time: \u201c{asked}\u201d", "resume", " to go on")]
        if app.chat and (now := next((c for c in old if c["run"] == app.chat.run_id), None)):
            asked = shortened(now["began"], room)
            return [note(f"Still talking about \u201c{asked}\u201d", "new", " to start over")]
        return []

    def tell(self) -> None:
        self.look()  # home says it in its own place

    def pick(self, at: int) -> bool:
        self.picked = at
        self.look()
        return True

    def go_tab(self, step: int) -> bool:
        n = len(self.hints)
        return self.pick((self.picked + step) % n if self.picked >= 0 else 0 if step > 0 else n - 1)

    def go_rows(self, step: int) -> bool:
        """Down goes into the hints, and up out of them. Otherwise the arrows are for what was
        typed before."""
        across = 2 if self.size.width >= 80 else 1
        if self.picked < 0:
            return step > 0 and self.app.at == len(self.app.history) and self.pick(0)
        at = self.picked + step * across
        return self.pick(-1 if at < 0 else min(at, len(self.hints) - 1))

    def go_side(self, step: int) -> bool:
        return self.picked >= 0 and self.pick(min(len(self.hints) - 1, max(0, self.picked + step)))

    def go_open(self) -> None:
        if self.picked >= 0:
            word = self.hints[self.picked][0]
            self.pick(-1)
            self.app.do(word)

    @on(TextArea.Changed)
    def typing(self) -> None:
        if self.picked >= 0:
            self.pick(-1)


# --- pages to read -------------------------------------------------------------------------------


class Output(Page):
    """What one command printed, from its first line."""

    reader = "#body"

    def __init__(self, title: str, text: str = ""):
        super().__init__()
        self.title_, self.lines = title, [Text(text, NORMAL)] if text else []
        self.args: list[str] = []  # the command to run when it opens
        self.then = None  # what to do after it worked
        self.proc: asyncio.subprocess.Process | None = None
        self.began, self.stopped = time.monotonic(), False
        self.unread = False  # it ended while the person was somewhere else
        self.picked = -1  # which of the next steps tab is on
        self.offers: tuple[tuple[str, str], ...] = ()  # lines to try, on a page about a command

    def on_screen_resume(self) -> None:
        super().on_screen_resume()
        self.unread = False

    def compose(self) -> ComposeResult:
        yield Head()
        with VerticalScroll(id="body"):
            yield Static(id="text")
            yield Static(id="busy")
            yield Static(id="then")
        yield Box()
        yield Foot(("esc", "back"), ("/", "commands"))

    def on_mount(self) -> None:
        super().on_mount()
        self.query_one(Head).say(self.title_)
        if self.args:
            self.run_command(self.args)
        self.draw()

    def on_resize(self) -> None:
        super().on_resize()
        self.call_after_refresh(self.draw)

    @property
    def going(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    def draw(self) -> None:
        if not self.is_mounted:
            return
        wide = (self.query_one("#body").content_size.width or self.size.width) - 1  # the bar
        self.query_one("#text", Static).update(
            Text("\n").join(x for line in self.lines for x in fitted(line, min(100, wide)))
        )
        what = BUSY.get(self.args[0], "working") if self.args else ""
        doing = busy(what, time.monotonic() - self.began) if self.going else Text("")
        self.query_one("#busy", Static).update(doing)
        self.query_one("#busy").display = self.going
        steps = [Text("Try one" if self.offers else "What next?", WHITE)] if self.next else []
        room = max(20, *(len(word) + 3 for word, _ in self.next)) if self.next else 0
        for i, (word, what) in enumerate(self.next):
            on_it = i == self.picked
            steps.append(Text.assemble(("› " if on_it else "  ", BLUE), (word.ljust(room), WHITE),
                                       no_wrap=True))  # fmt: skip
            if room + len(what) + 2 > wide:
                steps.append(Text("    "))
            steps[-1].append(what, WHITE if on_it else LABEL)
        self.query_one("#then", Static).update(Text("\n").join(steps))
        self.query_one("#then").display = bool(steps)
        self.call_after_refresh(self.keys)

    @property
    def next(self) -> list[tuple[str, str]]:
        """What makes sense after this command: what to type, and what it does."""
        if self.offers:
            return list(self.offers)
        if not self.args or self.going or self.proc is None or self.proc.returncode:
            return []
        if self.args[0] == "test":
            idea = plain.name(self.args[1])
            return [("trades", "see each win and loss"),
                    (f"screen {idea}", "the stocks that match right now"),
                    ("test", "try another idea")]  # fmt: skip
        return {
            "demo": [("trades", "see every win and loss"), ("test", "try an idea yourself"),
                     ("team", "let agents look for ideas")],
            "stocks": [("test", "try an idea on them"), ("team", "let agents look for ideas")],
        }.get(self.args[0], [])  # fmt: skip

    def go_tab(self, step: int) -> bool:
        if n := len(self.next):
            at = self.picked + step if self.picked >= 0 else 0 if step > 0 else n - 1
            self.picked = at % n
            self.draw()
            self.query_one("#body").scroll_end(animate=False)
        return bool(n)

    def go_open(self) -> None:
        if self.next:
            word, self.picked = self.next[max(0, self.picked)][0], -1
            self.app.keeps = True  # esc comes back here
            self.app.do(word)
            self.app.keeps = False

    def go_rows(self, step: int) -> bool:
        """Down reads on and up goes back, while there is something to read. After that the arrows
        are for what was typed before."""
        body = self.query_one("#body", VerticalScroll)
        there = body.scroll_y < body.max_scroll_y if step > 0 else body.scroll_y > 0
        if there and self.app.at == len(self.app.history):
            body.scroll_relative(y=2 * step, animate=False)
            self.call_after_refresh(self.keys)
            return True
        return False

    def go_page(self, step: int) -> bool:
        super().go_page(step)
        self.call_after_refresh(self.keys)
        return True

    def keys(self) -> None:
        if not self.query("#body"):  # it was closed in the meantime
            return
        body = self.query_one("#body", VerticalScroll)
        page = max(1, body.size.height - 2)
        pages = 1 + -(-round(body.max_scroll_y) // page)
        at = min(pages, 1 + -(-round(body.scroll_y) // page))
        more = (("page down", f"reads on, {at} of {pages}"),) if at < pages else (
            ("page up", f"goes back, {at} of {pages}"),) if pages > 1 else ()  # fmt: skip
        stop = (("ctrl+c", "stops it"), ("esc", "leaves it running")) if self.going else (
            ("esc", "back"),)  # fmt: skip
        then = (("tab", "picks what is next"),) if self.next else ()
        self.query_one(Foot).say(*stop, *(() if self.going else more), *then, ("/", "commands"),
                                 ("?", "shortcuts"))  # fmt: skip

    @work
    async def run_command(self, args: list[str]) -> None:
        wide = max(30, self.size.width - 6)
        self.began = time.monotonic()
        self.proc = proc = await self.app.start(args, asyncio.subprocess.PIPE, wide)
        if self.stopped:  # before there was anything to stop
            interrupt(proc.pid)
        ticking = self.set_interval(0.5, self.tick)
        self.draw()
        while line := await proc.stdout.readline():
            text = here(line.decode(errors="replace").rstrip("\n"))
            self.lines.append(marked(Text.from_ansi(text)))
        await proc.wait()
        ticking.stop()
        while self.lines and not self.lines[-1].plain.strip():
            self.lines.pop()
        while self.lines and not self.lines[0].plain.strip():
            self.lines.pop(0)
        if self.stopped:
            self.lines += [Text(""), Text("You stopped it.", WHITE)]
        elif not self.lines:
            self.lines = [Text("It ended without saying anything.", NORMAL)]
        self.draw()
        if self.is_mounted:
            seconds = time.monotonic() - self.began
            self.query_one(Head).say(self.title_, f"took {took(seconds)}" if seconds > 3 else "")
            self.query_one("#body").scroll_home(animate=False)
        self.unread = self.app.screen is not self and not self.stopped
        if self.app.screen is self and self.then and proc.returncode == 0:
            self.then()

    def tick(self) -> None:
        self.draw()
        if self.is_mounted:
            self.query_one("#body").scroll_end(animate=False)

    def halt(self) -> None:
        hard, self.stopped = self.stopped, True
        if self.proc:
            interrupt(self.proc.pid, hard)


def fitted(line: Text, width: int) -> list[Text]:
    """A printed line in the width there is. Prose goes on in the next line; a row of a table, with
    its gaps, and a line to copy do not."""
    words = line.plain
    inset = len(words) - len(words.lstrip())
    if line.cell_len <= width or inset > 3 or "  " in words.strip():
        return [line]
    rows = line[inset:].wrap(None, max(10, width - inset))
    return [Text(" " * inset) + x for x in rows]


class Help(Output):
    """Every command, how to talk to it, and the keys."""

    def __init__(self):
        super().__init__("help")

    def on_mount(self) -> None:
        super().on_mount()
        self.query_one(Head).say("help", "Is this stock idea real, or just luck?")

    def on_resize(self) -> None:
        super().on_resize()
        rows = [Text(plain.WHAT, WHITE), Text(""),
                Text(TALKING if self.size.width > 90 else self.short(TALKING), NORMAL),
                Text("")]  # fmt: skip
        for group, names in commands.help_text(True):
            rows.append(Text(group, WHITE))
            rows += [Text("" if i else f"  {a:20}", NORMAL) + (Text(" " * 22) if i else "") + x
                     for a, b in names
                     for i, x in enumerate(wrapped(b, self.size.width - 28, LABEL))]  # fmt: skip
            rows.append(Text(""))
        rows += [Text("Keys", WHITE), Text(KEYS, NORMAL), Text(""),
                 Text("A command that is also a normal word can start with a slash: /test. In a "
                      "normal terminal each one works too, with ont in front: ont trades.",
                      LABEL)]  # fmt: skip
        self.lines = rows
        self.draw()

    @staticmethod
    def short(text: str) -> str:
        return "\n".join(line[:55].rstrip() for line in text.split("\n"))


# --- the trades ----------------------------------------------------------------------------------


def result_cells(t: dict) -> tuple[Text, Text]:
    sign, colour = plain.SIGNS[t["result"]]
    return Text(sign, colour), Text(plain.pct(t["return"]), colour, justify="right")


def named(rows: list[tuple[str, str, str]], wide: int, width: int) -> list[Text]:
    """Lines of (name, words, colour), with the names in a column of their own."""
    return [Text(f"{'' if i else name:{wide}}", LABEL) + line for name, words, style in rows
            for i, line in enumerate(wrapped(words, width - wide, style))]  # fmt: skip


def number(text: str) -> Text:
    return Text(text, justify="right")


def that_fit(columns: list[tuple[str, int]], room: int, spare: tuple[str, ...]) -> list[str]:
    """The columns to show in this width: without the spare ones, in this order, until they fit."""
    names, wide = [c for c, _ in columns], dict(columns)
    for name in spare:
        if sum(wide[c] for c in names) + 3 > room:  # the mark, and the bar to scroll with
            names.remove(name)
    return names


class Deck(Page):
    """The trades of one test, next to what the agents are doing."""

    mover = "DataTable"
    ORDERS = ("newest first", "most money lost first", "most money made first")
    COLUMNS = [("Stock", 8), ("Bought", 14), ("Sold", 14), ("Why it sold", 14), ("Result", 8),
               ("Return", 9), ("Money", 12)]  # fmt: skip

    def __init__(self, run: str, stock: str | None = None):
        super().__init__()
        self.run_id, self.stock = run, stock
        self.deck: dict | None = None
        self.rows: list[dict] = []
        self.order = 0

    def compose(self) -> ComposeResult:
        yield Head()
        with Horizontal(id="panes"):
            yield Side(id="left")
            with Vertical(id="right"):
                yield Growth()
                yield Static(id="verdict")
                yield Static(id="caption")
                yield Rows()
        yield Box("Ask about these trades, or type / for commands")
        yield Foot(("esc", "leaves" if self.app.first is self else "back"), ("enter", "opens"),
                   ("tab", "sorts"), ("left/right", "other tests"),
                   ("?", "shortcuts"))  # fmt: skip

    def on_mount(self) -> None:
        super().on_mount()
        self.load(self.run_id)

    def on_resize(self) -> None:
        super().on_resize()
        if self.deck:
            self.call_after_refresh(self.fill)

    def load(self, run: str) -> None:
        self.run_id = run
        d = self.deck = views.deck(self.app.ws, views.find_run(self.app.ws, run))
        for part in (self.query_one(Side), self.query_one(Growth)):
            part.deck = d
            part.refresh()
        words = f"{plain.judgement(d['test'])} {plain.before(d['said_before'])}".strip()
        self.query_one("#verdict", Static).update(Text(words, NORMAL))
        self.fill()

    def head(self) -> None:
        test, t = self.deck["test"], self.deck["totals"]
        rate = f"{t['wins'] / t['trades']:.0%}" if t["trades"] else "none"
        numbers = (("Account", f"${test['account_usd']:,.2f}", WHITE),
                   ("Profit", plain.money(t["profit_usd"]), WHITE),
                   ("Wins", str(t["wins"]), plain.WIN), ("Losses", str(t["losses"]), plain.LOSS),
                   ("Win rate", rate, WHITE))  # fmt: skip
        runs = [r["run"] for r in self.deck["tests"]]
        kind = "" if test["kind"] == "backtest" else test["kind"]
        which = [
            plain.own_settings(test),
            kind,
            f"test {runs.index(self.run_id) + 1} of {len(runs)}",
        ]
        self.query_one(Head).say(
            f"{plain.name(test['idea'])}, {plain.VERDICTS[test['verdict']]}", plain.prices(test),
            ", ".join(x for x in which if x not in ("", "standard")),
            numbers[1:4] if self.has_class("tiny") else numbers)  # fmt: skip

    def fill(self) -> None:
        self.head()
        table = self.query_one(Rows)
        every = [t for t in self.deck["trades"] if self.stock in (None, t["stock"])]
        self.rows = every if self.order % 4 in (0, 3) else sorted(
            every, key=lambda t: t["money_usd"], reverse=self.order == 2)  # fmt: skip
        what = plain.count(len(self.rows), "trade") + (f" in {self.stock}" if self.stock else "")
        self.query_one("#caption", Static).update(
            Text(f"{what}, {self.ORDERS[self.order % 4 % 3]}", WHITE)
        )
        self.set_class(self.order == 3, "other")
        shown = that_fit(self.COLUMNS, table.content_size.width or self.app.size.width - 4,
                         ("Why it sold", "Bought", "Money", "Sold"))  # fmt: skip
        rows = []
        for x in self.rows:
            result, back = result_cells(x)
            cells = {"Stock": Text(x["stock"], WHITE), "Bought": plain.day(x["bought"]),
                     "Sold": plain.day(x["sold"]), "Why it sold": plain.WHY[x["why_sold"]],
                     "Result": result, "Return": back,
                     "Money": number(plain.money(x["money_usd"]))}  # fmt: skip
            rows.append([cells[words] for words in shown])
        table.fill([(number(w) if w in ("Return", "Money") else w, dict(self.COLUMNS)[w])
                    for w in shown], rows, table.cursor_row)  # fmt: skip

    def go_tab(self, step: int) -> None:
        """Another order; in a narrow window also the wins and losses by stock."""
        self.order = (self.order + step) % (4 if self.has_class("narrow") else 3)
        self.query_one(DataTable).move_cursor(row=0)
        self.fill()

    def go_side(self, step: int) -> None:
        runs = [r["run"] for r in self.deck["tests"]]
        if len(runs) < 2:
            self.box.say("This is the only test so far. Type test to make another.")
            return
        self.stock = None
        self.query_one(DataTable).move_cursor(row=0)
        self.load(runs[(runs.index(self.run_id) + step) % len(runs)])
        self.box.say(f"Test {runs.index(self.run_id) + 1} of {len(runs)}.")

    def go_open(self) -> None:
        if self.rows:
            self.app.push_screen(Trade(self.deck, self.rows, self.query_one(DataTable).cursor_row))

    @on(DataTable.RowSelected)
    def opened(self, event: DataTable.RowSelected) -> None:
        self.go_open()


class Tests(Page):
    """Every test, to compare and to open."""

    mover = "DataTable"
    ORDERS = ("newest first", "most made first", "most lost first", "sorted by idea")
    COLUMNS = [("When", 17), ("Idea", 22), ("Settings", 24), ("Prices", 12), ("Verdict", 15),
               ("Wins", 5), ("Losses", 8), ("Money", 12), ("Worst trade", 13)]  # fmt: skip
    NUMBERS = ("Wins", "Losses", "Money", "Worst trade")

    def compose(self) -> ComposeResult:
        yield Head()
        yield Rows()
        yield Box()
        yield Foot(("esc", "back"), ("up/down", "next test"), ("enter", "opens"),
                   ("tab", "sorts"), ("?", "shortcuts"))  # fmt: skip

    def on_mount(self) -> None:
        self.order, self.tests = 0, []
        super().on_mount()

    def on_screen_resume(self) -> None:
        super().on_screen_resume()
        now = views.runs(self.app.ws, 100)["tests"]  # there may be a new one
        if len(now) != len(self.tests):
            self.every = self.tests = now
            self.sort()

    def sort(self) -> None:
        def made(t: dict) -> float:
            return t["totals"]["profit_usd"]

        self.tests = [
            self.every, sorted(self.every, key=made, reverse=True), sorted(self.every, key=made),
            sorted(self.every, key=lambda t: t["idea"]),
        ][self.order]  # fmt: skip
        good = sum(t["verdict"] == "positive_in_backtest" for t in self.tests)
        self.query_one(Head).say(
            "tests", f"{plain.count(len(self.tests), 'test')}, {good or 'none'} better than luck, "
                     f"{self.ORDERS[self.order]}",
            "The more you test, the stricter it gets, so an old verdict can change.")  # fmt: skip
        self.fill()

    def go_tab(self, step: int) -> None:
        self.order = (self.order + step) % len(self.ORDERS)
        self.query_one(Rows).move_cursor(row=0)
        self.sort()

    def on_resize(self) -> None:
        super().on_resize()
        self.call_after_refresh(self.fill)

    def fill(self) -> None:
        one = ("Prices",) if len({t["dataset"] for t in self.tests}) == 1 else ()
        shown = that_fit(self.COLUMNS, self.app.size.width - 4, (
            "Worst trade", *one, "When", "Settings", "Prices", "Losses", "Wins"))  # fmt: skip
        rows = []
        for t in self.tests:
            all_ = t["totals"]
            cells = {"When": plain.ago(t["created_at"]), "Idea": Text(plain.name(t["idea"]), WHITE),
                     "Settings": shortened(plain.own_settings(t), 23), "Prices": t["dataset"],
                     "Verdict": plain.VERDICTS[t["verdict"]], "Wins": number(str(all_["wins"])),
                     "Losses": number(str(all_["losses"])),
                     "Money": number(plain.money(all_["profit_usd"])),
                     "Worst trade": number(plain.pct(all_["worst"]))}  # fmt: skip
            rows.append([cells[w] for w in shown])
        table = self.query_one(Rows)
        table.fill([(number(w) if w in self.NUMBERS else w, dict(self.COLUMNS)[w]) for w in shown],
                   rows, table.cursor_row)  # fmt: skip

    def go_open(self) -> None:
        self.app.push_screen(Deck(self.tests[self.query_one(Rows).cursor_row]["run"]))

    @on(DataTable.RowSelected)
    def opened(self, event: DataTable.RowSelected) -> None:
        self.go_open()


class Trade(Page):
    """One trade opened up, with the list to go through them."""

    mover = "DataTable"

    def __init__(self, deck: dict, rows: list[dict], row: int):
        super().__init__()
        self.deck, self.rows, self.row = deck, rows, row
        self.data: Dataset | None = None

    def compose(self) -> ComposeResult:
        yield Head()
        with Horizontal(id="panes"):
            with Vertical(id="left"):
                yield Rows()
                yield Strip()
            with Vertical(id="right"):
                yield Prices()
                with VerticalScroll(id="about"):
                    yield Static(id="facts")
        yield Box("Ask about this trade, or type / for commands")
        yield Foot(("esc", "back"), ("up/down", "next trade"))

    def on_mount(self) -> None:
        super().on_mount()
        head = self.app.screen_stack[-2].query(Head)
        if head:
            h = head.first()
            self.query_one(Head).say(h.title, h.about, h.more, h.numbers)
        self.query_one(Rows).fill(
            [("Stock", 7), ("Sold", 9), ("Result", 7), (number("Return"), 8)],
            [[Text(x["stock"], WHITE), plain.month(x["sold"]), *result_cells(x)]
             for x in self.rows], self.row)  # fmt: skip
        self.query_one(Strip).trades = self.deck["trades"]
        self.load_prices()

    def on_resize(self) -> None:
        super().on_resize()
        self.show(self.row)

    def on_screen_resume(self) -> None:
        super().on_screen_resume()
        self.call_after_refresh(self.show, self.row)  # the window may have another size now

    def action_leave(self) -> None:
        """Back to the list, on the trade that was looked at last."""
        below = self.app.screen_stack[-2]
        super().action_leave()
        if isinstance(below, Deck):
            below.query_one(DataTable).move_cursor(row=self.row)

    @background
    def load_prices(self) -> None:
        try:
            data = self.app.ws.load_dataset(self.deck["test"]["dataset"])
        except ValueError:  # the prices were removed or changed since: show the trade without them
            return
        tell_app(self.app, self.with_prices, data)

    def with_prices(self, data: Dataset) -> None:
        self.data = data
        if self.is_mounted and self.is_attached:
            self.show(self.row)

    @on(DataTable.RowHighlighted)
    def moved(self, event: DataTable.RowHighlighted) -> None:
        self.show(event.cursor_row)

    def show(self, row: int) -> None:
        self.row = row
        t, test = self.rows[row], self.deck["test"]
        prices = self.query_one(Prices)
        prices.trade = t
        prices.prices = views.prices_around(self.data, t) if self.data else None
        prices.refresh()
        stop = t["settings"]["stop_pct"]
        why = {"time": f"the open after {t['settings']['hold_days']} trading days",
               "stop": f"the open after a close {stop:.0%} down",
               "delisted": "the last price it had"}[t["why_sold"]]  # fmt: skip
        colour = plain.SIGNS[t["result"]][1]
        rows = [("Result", f"{plain.pct(t['return'])}  {plain.money(t['money_usd'])}", colour),
                ("Bought at", f"{t['buy_price']:,.2f}, for {plain.money(t['put_in_usd'], False)} "
                              f"of the ${test['start_usd']:,.0f} account", NORMAL),
                ("Sold at", f"{t['sell_price']:,.2f}, {why}", NORMAL)]  # fmt: skip
        same = [
            f"{words} {plain.pct(x)}"
            for words, x in (
                ("the market", t["benchmark_return"]),
                ("these stocks on average", t["peers_return"]),
            )
            if x is not None
        ]
        if same:
            rows.append(("Same days", ", ".join(same), NORMAL))
        rows += [("Costs", f"{plain.money(t['costs_usd'], False)} for trading, taken off above",
                  NORMAL),
                 ("Rule", f"{plain.name(test['idea'])}: {commands.settings(t['settings'])}",
                  NORMAL)]  # fmt: skip
        pane = self.query_one("#right").content_size
        body = named(rows, 11, pane.width - 1)
        if t["why_sold"] == "stop":
            note = "Selling at a stop limits a loss. The price you get can still be lower."
            body += wrapped(note, pane.width - 1, LABEL)
        self.query_one("#facts", Static).update(Text("\n").join(body))
        # the chart keeps nine lines when it can; what does not fit under it is there to scroll
        chart = 2 if pane.height < 13 else 9
        self.query_one("#about").styles.max_height = max(3, pane.height - chart)
        self.call_after_refresh(self.keys)

    def keys(self) -> None:
        about = self.query_one("#about")
        more = (("page down", "reads on"),) if about.max_scroll_y > about.scroll_y else ()
        self.query_one(Foot).say(("esc", "back"), ("up/down", "next trade"), *more,
                                 ("?", "shortcuts"))  # fmt: skip

    def go_page(self, step: int) -> bool:
        about = self.query_one("#about")
        if not about.max_scroll_y:
            return super().go_page(step)
        about.scroll_relative(y=step * max(1, about.size.height - 1), animate=False)
        self.call_after_refresh(self.keys)
        return True


# --- talking to agents ---------------------------------------------------------------------------


class Agents(Page):
    """The agents at work and the conversation with them, or with the assistant."""

    reader = "#right"

    def __init__(self, run: str | None = None):
        super().__init__()
        self.run_id = run
        self.proc: asyncio.subprocess.Process | None = None
        self.log_file: Path | None = None
        self.asked: str | None = None  # a question whose run has not opened yet
        self.queue: list[str] = []  # what was typed before that, for the next question
        self.no_answer: list[tuple[int, str, str]] = []  # (how much came before, question, why)
        self.began, self.stopped = 0.0, False
        self.to = talk.EVERYONE
        self.now: dict | None = None
        self.drawn: object = None
        self.left = ("", "")  # the agent that answered last, and what is left of its plan
        self.left_after: object = None  # the answer after which that was read
        self.args: list[str] = []  # what to start when it opens
        self.first_question = ""
        self.unread = False  # an answer came while the person was somewhere else
        self.follows = True  # the end stays in view, until the person scrolls up

    def compose(self) -> ComposeResult:
        yield Head()
        with Horizontal(id="panes"):
            yield Static(id="left")
            with VerticalScroll(id="right"):
                yield Static(id="said")
        yield Static(id="people")
        yield Box()
        yield Foot(("esc", "back"), ("ctrl+c", "stop"))

    def on_mount(self) -> None:
        super().on_mount()
        self.watch(self.query_one("#right"), "scroll_y", self.scrolled, init=False)
        self.look()
        self.set_interval(0.5, self.look)
        if self.args:
            self.begin(self.args)
        elif self.first_question:
            self.answer(self.first_question)

    def on_screen_resume(self) -> None:
        self.unread, self.drawn = False, None
        super().on_screen_resume()
        self.look()

    def on_resize(self) -> None:
        super().on_resize()
        self.drawn = None
        self.call_after_refresh(self.look)

    def scrolled(self) -> None:
        box, before = self.query_one("#right", VerticalScroll), self.follows
        self.follows = box.max_scroll_y - box.scroll_y < 2
        if before != self.follows:
            self.drawn = None
            self.look()

    @property
    def starting(self) -> bool:
        """The program runs and has not opened its run yet."""
        return self.now is None and self.began > 0 and (
            self.proc is None or self.proc.returncode is None)  # fmt: skip

    @property
    def chatting(self) -> bool:
        return self.asked is not None or bool(self.now and self.now["what"] == "ask") \
            or bool(self.no_answer)  # fmt: skip

    @property
    def answering(self) -> bool:
        """esc stops an answer first, also when something is typed in the box: that stays."""
        return self.chatting and self.working and not self.stopped

    @property
    def working(self) -> bool:
        return self.asked is not None or self.starting or bool(self.now and not self.now["over"])

    @work(exclusive=True)
    async def begin(self, args: list[str]) -> None:
        """Start a team or a blind test, and follow the run it opens."""
        self.run_id = None
        await self.follow_run(args)

    @work(exclusive=True)
    async def answer(self, question: str) -> None:
        """Ask the assistant, and then what was typed in the meantime."""
        while question:
            self.asked, self.follows = question, True
            after = ["--after", self.run_id] if self.run_id else []
            before = self.run_id
            await self.follow_run(["ask", *after, "--", question])
            if self.run_id == before or self.proc.returncode and not self.stopped:
                self.no_answer.append((len(self.now["talk"]) if self.now else 0, question
                                       if self.run_id == before else "", self.why()))  # fmt: skip
            self.asked = None
            # after a stop only what was typed since then is asked; the up arrow has the rest
            question = "\n".join(self.queue if self.stopped else self.left_over())
            self.queue.clear()
            self.unread |= self.app.screen is not self and not self.stopped
        self.drawn = None
        self.look()

    async def follow_run(self, args: list[str]) -> None:
        self.began, self.stopped, self.proc = time.monotonic(), False, None
        fd, name = tempfile.mkstemp(prefix="ontivum-", suffix=".log")
        self.log_file = Path(name)
        self.proc = proc = await self.app.start(args, fd, max(30, self.size.width - 10))
        os.close(fd)
        if self.stopped:  # before there was anything to stop
            interrupt(proc.pid)
        self.look()
        while proc.returncode is None:
            mine = [r for r in talk.going_on(self.app.ws) if r["pid"] == proc.pid]
            if mine:
                self.run_id, self.asked = mine[0]["run"], None
                if self.stopped:
                    talk.halted(self.app.ws, self.run_id)
                self.look()
                break
            await asyncio.sleep(0.2)
        await proc.wait()
        if self.run_id and not self.stopped:  # a run so quick that it was over before the look
            self.asked = None
        self.look()

    def left_over(self) -> list[str]:
        """What the assistant did not get to read before it was done."""
        missed = []
        if self.run_id and self.now:
            missed = [t["text"] for t in talk.follow(self.app.ws, self.run_id)["talk"]
                      if t["kind"] == "say" and self.missed(t)]  # fmt: skip
        return missed + self.queue

    @staticmethod
    def missed(message: dict) -> bool:
        return all(got["state"] == "missed" for got in message["agents"].values())

    def why(self) -> str:
        """Why there is no answer, from what the program printed."""
        if self.stopped:
            return "You stopped it. The up arrow brings your question back."
        return self.printed().strip() or "It stopped without saying why."

    def halt(self) -> None:
        """Stop everything this screen shows. The second time it does not wait for anybody."""
        hard, self.stopped = self.stopped, True
        if self.queue and not hard:  # what waited for its turn goes back into the box
            if not self.box.line.value:
                self.box.line.box.meant = "\n".join(self.queue)
                self.box.put("\n".join(self.queue))
            self.queue.clear()
        run = self.run_id if self.asked is None else None
        if run and self.now and not self.now["over"]:
            talk.halted(self.app.ws, run)
        pid = next((r["pid"] for r in talk.going_on(self.app.ws) if r["run"] == run), None)
        if pid is None and self.proc and self.proc.returncode is None:
            pid = self.proc.pid
        if pid:
            interrupt(pid, hard)

    def action_leave(self) -> None:
        """esc stops an answer, as in other assistants, and then goes back. A team goes on."""
        if self.answering:
            self.halt()
            self.look()
        else:
            super().action_leave()

    def look(self) -> None:
        """Read how things stand and draw it, when something changed."""
        was_working = self.working
        self.now = talk.conversation(self.app.ws, self.run_id) if self.run_id else None
        if not self.is_mounted:
            return
        if was_working and not self.working:
            self.box.say("")  # it was about the work
        width = self.query_one("#right").content_size.width
        ended = self.proc and self.proc.returncode
        state = repr((self.now, self.asked, self.queue, self.to, width, self.printed(), ended,
                      choice.chosen(), self.left, self.stopped,
                      self.working and int(time.monotonic() * 2)))  # fmt: skip
        if state == self.drawn:
            return
        self.drawn = state
        self.set_class(self.chatting, "chat")
        used = self.now["used"] if self.now else []
        if used and self.chatting and self.left_after != len(used):
            self.left_after = len(used)
            self.read_plan(used[-1]["by"])
        self.box.line.placeholder = (
            "Say something back, or type / for commands" if self.chatting else
            "Write to them, or type / for commands" if self.working else
            "Ask anything, or type / for commands")  # fmt: skip
        many = len(self.names()) > 2 and not self.chatting
        stop = (("ctrl+c", "stops one or all" if many else "stops it"),) \
            if self.working and not self.stopped else ()  # fmt: skip
        below = () if self.follows else (("end", "shows what is new"),)
        who = (("tab", "picks who gets it"),) if self.working and self.names() else ()
        esc = "stops it" if stop and self.chatting else "back"
        self.query_one(Foot).say(("esc", esc), *below, *(() if self.chatting else stop), *who,
                                 ("/", "commands"), ("?", "shortcuts"))  # fmt: skip
        self.draw_head()
        self.query_one("#left", Static).update(self.agents(LEFT))
        self.query_one("#people", Static).update(self.people())
        follows = self.follows
        self.query_one("#said", Static).update(self.said(max(20, width - 2)))
        if follows:
            self.call_after_refresh(self.query_one("#right").scroll_end, animate=False)

    @background
    def read_plan(self, agent: str) -> None:
        """What is left of the plan after an answer. The agent is asked, which uses nothing."""
        windows = all_agents.limits(agent)[0] or []
        if windows:
            least = max(windows, key=lambda w: w.used).shown()
            when = "this week" if least["name"] == "week" else f"of the {least['name']}"
            self.left = (agent, f"{least['left_percent']}% left {when}")

    def printed(self) -> str:
        """What the program printed, for when it stopped before any agent ran."""
        text = self.log_file.read_text(errors="replace")[-4000:] if self.log_file else ""
        text = here(Text.from_ansi(text).plain)
        if "Traceback (most recent call last)" in text:  # it broke before it could say so itself
            return broke(text.strip().splitlines()[-1], self.log_file)
        return text

    def draw_head(self) -> None:
        n = self.now
        if n is None or self.chatting:
            doing = "the assistant" if self.chatting else "starting the agents"
            now, (agent, left) = choice.chosen(), self.left
            who = f"{choice.label(now)}, on your own plan" if self.chatting else ""
            plan = ((f"{all_agents.NAMES[agent]} plan", left, WHITE),) \
                if left and self.chatting and now["agent"] in (None, agent) else ()  # fmt: skip
            self.query_one(Head).say(doing, who, "Type agents to pick who answers."
                                     if self.chatting else "", plan)  # fmt: skip
            return
        rounds = n.get("rounds")
        self.query_one(Head).say(
            n["what"],
            f"{n['dataset']}, {said_by(n)}",
            ("stopped" if n["over"] else "stopping")
            if n["stopped"]
            else "finished"
            if n["over"]
            else "at work",
            (
                (("Round", f"{n['round'] or 1}" + (f" of {rounds}" if rounds else ""), WHITE),)
                if n["what"] == "team"
                else ()
            )
            + (("Time", clock(n["seconds"]), WHITE),)
            + ((("Limit", f"${n['budget']:.2f} per agent", WHITE),) if n["budget"] else ()),
        )

    def agents(self, width: int) -> Text:
        n = self.now
        if n is None:
            return Text("Agents", WHITE)
        rows = [Text("Agents", WHITE), Text("")]
        for a in n["agents"]:
            dot, doing, spent = self.state_of(a)
            rows += [sides(Text.assemble(dot, (a["name"], WHITE)), Text(spent, LABEL), width),
                     Text(f"  {doing}", LABEL), Text("")]  # fmt: skip
        if n["used"]:
            rows += [Text("─" * width, RULE), Text("Used so far", WHITE), Text("")]
            for who, u in choice.add_up(n["used"]).items():
                rows += [*wrapped(f"{all_agents.NAMES[who]}: {choice.tokens(u | dict(by=who))}",
                                  width, LABEL), Text("")]  # fmt: skip
        note = ""
        if n["what"] == "blind":
            note = ("Agents in a blind test can't be texted: a hint could give the answer away. "
                    "ctrl+c stops the test.")  # fmt: skip
        else:
            if ideas := self.ideas():
                rows += [Text("─" * width, RULE), Text("Ideas", WHITE), Text("")]
                for x in ideas[-8:]:
                    rows.append(sides(Text(plain.name(x["idea"]), NORMAL), Text(state(x), LABEL),
                                      width))  # fmt: skip
                rows.append(Text(""))
            if not n["over"]:
                note = ("They keep working while you type, and read your message after the step "
                        "they are on. stop prices stops one of them.")  # fmt: skip
        if note:
            rows += [Text("─" * width, RULE), *wrapped(note, width, LABEL)]
        return Text("\n").join(rows)

    def state_of(self, a: dict) -> tuple[tuple[str, str], str, str]:
        """An agent's dot, what it is doing, and for how long it worked."""
        n, began, ended = self.now, a["began"], a["ended"]
        spent = "" if began is None else clock((n["seconds"] if ended is None else ended) - began)
        soon = "starts when they finish" if any(x["began"] for x in n["agents"]) else "starting"
        doing = {"working": DOING.get(a["doing"], "thinking"), "failed": "did not finish",
                 "waiting for you": "waiting for your answer", "stopped": "you stopped it",
                 "stopping": "stops after this step",
                 "not started": "did not start" if n["over"] else soon}.get(
                     a["state"], a["state"])  # fmt: skip
        busy_ = a["state"] in ("working", "waiting for you", "stopping")
        return ("● ", BLUE) if busy_ else ("○ ", LABEL), doing, spent

    def doing(self, width: int) -> list[Text]:
        """One line for each agent."""
        rows, wide = [], max(len(a["name"]) for a in self.now["agents"]) + 2
        for a in self.now["agents"]:
            dot, doing, spent = self.state_of(a)
            rows.append(sides(Text.assemble(dot, (a["name"].ljust(wide), WHITE), (doing, LABEL)),
                              Text(spent, LABEL), width))  # fmt: skip
        return rows

    def ideas(self) -> list[dict]:
        """What this team put on the board."""
        since = datetime.fromtimestamp(self.now["started_at"], UTC).isoformat(timespec="seconds")
        until = datetime.fromtimestamp(self.now["started_at"] + self.now["seconds"] + 1, UTC)
        return [x for x in board(self.app.ws).values()
                if since <= x["proposed_at"] <= until.isoformat(timespec="seconds")]  # fmt: skip

    def names(self) -> list[str]:
        if self.chatting or not self.now or self.now["what"] == "blind":
            return []
        return [talk.EVERYONE, *(a["name"] for a in self.now["agents"])]

    def to_write_to(self) -> list[tuple[str, str]]:
        """For the menu behind an @."""
        if not self.names() or self.now["over"]:
            return []
        return [(a["name"], self.state_of(a)[1]) for a in self.now["agents"]
                if a["state"] in ("working", "waiting for you", "not started")]  # fmt: skip

    def people(self) -> Text:
        if not self.names() or self.now["over"]:
            return Text("")
        row = Text.assemble((" To  ", LABEL), no_wrap=True, overflow="ellipsis")
        at_work = {a["name"] for a in self.now["agents"]
                   if a["state"] in ("working", "waiting for you")}  # fmt: skip
        for n in self.names():
            row.append("›" if n == self.to else " ", BLUE)
            if n != talk.EVERYONE:
                row.append("● " if n in at_work else "○ ", BLUE if n in at_work else LABEL)
            row.append(n, f"{WHITE} underline" if n == self.to else "#8F97AA").append("  ")
        return row

    def said(self, width: int) -> Text:
        rows: list[Text] = []

        def add(arrow: tuple[str, str], who: str, at: float | None, words: list[Text]) -> None:
            left = Text.assemble(arrow, " ", (who, WHITE))
            when = "" if at is None or self.chatting else clock(at)
            rows.append(sides(left, Text(when, LABEL), width))
            rows.extend(Text("  ") + x for x in words)

        def nobody(i: int) -> None:
            for at, (before, question, why) in enumerate(self.no_answer):
                if before != i:
                    continue
                if question:
                    add(("→", RED), "you", None, wrapped(question, width - 2, WHITE))
                    rows.append(Text(""))
                if USED_UP in why:  # the conversation says it already
                    why = f"No answer. {self.app.another()}"
                elif at and why == self.no_answer[at - 1][2] and "\n" in why:
                    why = "Still the same: nobody can answer yet. How to change that is above."
                rows.extend([*said_plainly(why, width), Text("")])

        items = self.now["talk"] if self.now else []
        receipts = self.now["used"] if self.now and self.chatting else []
        nobody(0)
        for i, t in enumerate(items, 1):
            if t["kind"] not in ("question", "say", "news") and USED_UP in t["text"][:80]:
                nobody(i)  # there is a line of its own about that
                continue
            later = "\n".join(x["text"] for x in items[i:] if x["kind"] == "question")
            again = self.chatting and t["kind"] == "say" and self.missed(t) and (
                t["text"] in later or self.asked and t["text"] in self.asked)  # fmt: skip
            if again:  # it came too late for one answer and was asked again as the next question
                pass
            elif t["kind"] in ("question", "say"):
                to = "" if self.chatting else f" to {t['to']}"
                add(("→", RED), f"you{to}", t["at"], wrapped(t["text"], width - 2, WHITE))
                status = self.status(t) if t["kind"] == "say" else ""
                rows += (
                    [Text("  ") + x for x in wrapped(status, width - 2, LABEL)] if status else []
                )
            elif t["kind"] == "news":
                rows += [Text("  ") + x for x in wrapped(t["text"], width - 2, NORMAL)]
            else:
                add(("←", BLUE), t["agent"], t["at"],
                    spoken(commands.said_inside(t["text"]), width - 2))  # fmt: skip
            if not again:
                rows.append(Text(""))
            for u in receipts:  # under the answer it paid for
                if u["after"] != i or "token" not in choice.receipt(u):
                    continue
                rows += [Text("  ") + x for x in wrapped(choice.receipt(u), width - 2, LABEL)]
                rows.append(Text(""))
            nobody(i)
        for words in ([self.asked] if self.asked is not None else []) + self.queue:
            add(("→", RED), "you", None, wrapped(words, width - 2, WHITE))
            if words is not self.asked:
                rows.append(Text("  goes in next", LABEL))
            rows.append(Text(""))
        rows += self.ending(items, width)
        return Text("\n").join(rows)

    def ending(self, items: list[dict], width: int) -> list[Text]:
        """The last lines: what is going on, or how it ended."""
        n, over = self.now, not self.working
        seconds = time.monotonic() - self.began if self.began else n["seconds"] if n else 0
        ended = self.proc is not None and self.proc.returncode is not None
        if not over and (self.stopped or self.asked is None and n and n["stopped"]):
            return [busy("stopping", seconds, "ctrl+c again ends it at once")]
        if items and items[-1]["kind"] == "ask" and not over:
            return [Text("  Answer yes or no, or write something else.", LABEL)]
        if self.chatting:
            if over:
                said = self.no_answer and self.no_answer[-1][0] == len(items)  # just above
                stopped = (n and n["stopped"] or self.stopped) and not said
                return [Text("You stopped it. The up arrow brings your question back.", LABEL)
                        ] if stopped else []  # fmt: skip
            a = n["agents"][0] if n and n["agents"] and self.asked is None else {}
            doing = DOING.get(a.get("doing"), "thinking")
            rows = [busy(doing, seconds, "esc stops it")]
            if seconds > 45:
                rows.append(Text("     A hard question can take a few minutes. You can go on "
                                 "typing.", LABEL))  # fmt: skip
            return rows
        if n is None:
            return said_plainly(self.why(), width) if ended else [
                busy("starting the agents", seconds)]  # fmt: skip
        if n["what"] == "blind":
            return wrapped(self.printed(), width, NORMAL) + ([] if over else [busy(
                "agents are practising", n["seconds"])])  # fmt: skip
        if not over:
            if not n["agents"]:
                return [busy("starting the agents", seconds)]
            if self.has_class("narrow"):  # there the list of agents has no pane of its own
                return self.doing(width)
            return [] if items else [Text("Nothing said yet. Ask them how it is going.", LABEL)]
        ideas = self.ideas()
        tested = [x for x in ideas if x.get("verdict")]
        good = [x for x in tested if x["verdict"] == "positive_in_backtest"]
        if n["stopped"] and not ideas:
            return wrapped("You stopped the team before it had an idea. Type team to start again.",
                           width, NORMAL)  # fmt: skip
        if not ideas and any(USED_UP in t["text"] for t in items):
            said = next((t["text"] for t in items if t["kind"] == "news" and USED_UP in t["text"]),
                        "The plan is used up.")  # fmt: skip
            return wrapped(f"The team could not work. {said} {self.app.another()}", width, WHITE)
        rows = [Text("You stopped the team." if n["stopped"] else "The team is done.", WHITE)]
        rows += wrapped(
            f"It came up with {plain.count(len(ideas), 'idea') if ideas else 'no new ideas'}"
            + (f" and tested {len(tested)}. " if ideas else ".")
            + (f"{len(good)} did better than luck on past prices. That can still fail on new ones."
               if good else "None did better than luck." if tested else ""),
            width, NORMAL)  # fmt: skip
        rows += [Text(f"  {plain.name(x['idea'])}: {state(x)}", NORMAL) for x in ideas]
        rows += [Text(""), *wrapped("Type board for the reasons, trades for the wins and losses, "
                                    "or team to go again.", width, LABEL)]  # fmt: skip
        return rows

    @staticmethod
    def status(message: dict) -> str:
        """Who read a message and when, or when they will. The same words count for several."""
        said: dict[tuple[str, str], list[str]] = {}
        for n, got in message["agents"].items():
            if got["state"] == "read":
                said.setdefault((f"read it at {clock(got['at'])}",) * 2, []).append(n)
            elif got["state"] == "waiting" and got["started"]:
                words = ("reads it after this step", "read it after the step they are on")
                said.setdefault(words, []).append(n)
            elif got["state"] == "waiting":
                said.setdefault(("reads it when it starts", "read it when they start"), []).append(
                    n
                )
            elif got["state"] == "missed":
                said.setdefault(("did not get to read it",) * 2, []).append(n)
        return " ".join(f"{' and '.join(filter(None, (', '.join(who[:-1]), who[-1])))} "
                        f"{words[len(who) > 1]}." for words, who in said.items())  # fmt: skip

    def go_tab(self, step: int) -> None:
        names = self.names()
        if names and self.working:
            at = names.index(self.to) if self.to in names else 0
            self.to = names[(at + step) % len(names)]
            self.look()

    @property
    def asks(self) -> bool:
        """An agent asked the person something and waits."""
        items = self.now["talk"] if self.now and self.working else []
        return bool(items) and items[-1]["kind"] == "ask"

    def send(self, text: str) -> bool:
        """Pass a typed line to the agents. False when there is nobody to pass it to."""
        if self.asked is not None or self.chatting and self.stopped:
            self.queue.append(text)
            self.look()
            return True
        if not self.now or self.now["over"]:
            return False
        to, typed = talk.ASSISTANT if self.chatting else self.to, text
        if text.startswith("@") and " " in text:
            to, text = text[1:].split(None, 1)
        if self.now["talk"] and self.now["talk"][-1]["kind"] == "ask":
            text = {"y": "yes", "n": "no"}.get(text.lower(), text)
            to = self.now["talk"][-1]["agent"] if to == talk.EVERYONE else to
        try:
            if self.now["what"] == "blind":
                raise WorkspaceError("A blind test can't be texted: a hint could give the answer "
                                     "away.")  # fmt: skip
            talk.tell(self.app.ws, text, to, self.run_id)
        except WorkspaceError as err:
            self.app.back_to_box(f"@{to} {text}" if to in typed else text, str(err), wrong=False)
        self.follows, self.drawn = True, None
        self.look()
        return True


def not_a_setting(words: list[str]) -> str:
    """What is wrong with what follows the name of an idea, if anything is."""
    try:
        for w in words:
            setting(w)
    except WorkspaceError as err:
        return str(err)
    return ""


def state(idea: dict) -> str:
    return plain.VERDICTS[idea["verdict"]] if idea.get("verdict") else plain.STATES[idea["state"]]


def said_plainly(text: str, width: int) -> list[Text]:
    """What a program printed: its first line stands out, and a line to copy is never broken."""
    rows = []
    for i, line in enumerate(text.split("\n")):
        style = WHITE if i == 0 or line.startswith("    ") else NORMAL
        rows += [Text(line, style)] if line.startswith("    ") else [
            marked(x) for x in wrapped(line, width, style)]  # fmt: skip
    return rows


def said_by(n: dict) -> str:
    """Who works in a run, with the model and effort that were asked for."""
    effort = f"{n['effort']} effort" if n.get("effort") else None
    return ", ".join(x for x in (" and ".join(n["by"]), n.get("model"), effort) if x)


# --- who answers ---------------------------------------------------------------------------------


class Column(Drawn):
    """A short list to pick from, next to others like it."""

    def __init__(self, name: str, title: str):
        super().__init__(id=name)
        self.title, self.rows = title, []
        self.at, self.mine, self.live = 0, "", False

    def fill(self, rows: list[tuple[str, str, str]], mine: str, keep: bool = False) -> None:
        """Rows as (id, words, remark). The one in use has a dot; the cursor stays or goes to it."""
        ids = [r[0] for r in rows]
        now = self.here if keep else None
        self.rows, self.mine = rows, mine
        self.at = ids.index(now) if now in ids else ids.index(mine) if mine in ids else 0
        self.refresh(layout=True)

    @property
    def here(self) -> str | None:
        return self.rows[self.at][0] if self.rows else None

    def get_content_height(self, container, viewport, width: int) -> int:
        return min(len(self.rows) + 1, 6 if self.screen.has_class("low") else 14)

    def move(self, step: int) -> None:
        self.at = (self.at + step) % max(1, len(self.rows))
        self.refresh()

    def draw(self, width: int, height: int) -> Text:
        room = height - 1
        first = max(0, min(self.at - room // 2, len(self.rows) - room))
        wide = max((len(words) for _, words, remark in self.rows if remark), default=0) + 2
        lines = [Text(self.title if self.rows else "", WHITE if self.live else LABEL)]
        for i, (key, words, remark) in enumerate(self.rows[first : first + room], first):
            on_it = self.live and i == self.at
            line = Text.assemble(("› " if on_it else "  ", BLUE),
                                 ("● " if key == self.mine else "  ", BLUE),
                                 (words.ljust(wide), WHITE if on_it else NORMAL),
                                 (remark, LABEL), no_wrap=True)  # fmt: skip
            line.truncate(width, overflow="ellipsis")
            lines.append(line)
        return Text("\n").join(lines)


class Pick(Page):
    """Who answers, with which model and effort; whose plan pays, what is left and what was used."""

    DEFAULT = "-"  # the id of "its own default"; no model or level is called that
    NAMES = ("agent", "model", "effort")

    def __init__(self, column: str = "agent"):
        super().__init__()
        self.rows: dict[str, dict] | None = None  # what the agents said about themselves
        self.on_ = column if column in self.NAMES else "agent"

    def compose(self) -> ComposeResult:
        yield Head()
        with Horizontal(id="columns"):
            for name, words in zip(self.NAMES, ("Agent", "Model", "Effort"), strict=True):
                yield Column(name, words)
        yield Static(id="facts")
        yield Box("Pick with the arrows and enter, or type it: claude opus high")
        yield Foot(("esc", "back"), ("arrows", "move"), ("enter", "picks"))

    def on_resize(self) -> None:
        super().on_resize()
        self.call_after_refresh(self.say)

    def on_mount(self) -> None:
        super().on_mount()
        self.rows = self.app.about_agents
        self.fill_agents()
        if choice.chosen()["agent"] is None:
            self.on_ = "agent"
        self.light()
        self.ask_them()

    @background
    def ask_them(self) -> None:
        got = {r["agent"]: r for r in views.agents(self.app.ws)["agents"]}
        tell_app(self.app, self.they_said, got)

    def they_said(self, got: dict) -> None:
        self.rows = self.app.about_agents = got
        if self.is_attached:
            self.fill_agents(keep=True)

    def column(self, name: str) -> Column:
        return self.query_one(f"#{name}", Column)

    def light(self) -> None:
        for name in self.NAMES:
            self.column(name).live = name == self.on_
            self.column(name).set_class(name == self.on_, "live")
            self.column(name).refresh()

    def fill_agents(self, keep: bool = False) -> None:
        rows = [(choice.ANY, "Any that is ready", "")]
        for key, name in all_agents.NAMES.items():
            r = (self.rows or {}).get(key)
            said = "" if r is None else "ready" if r["ready"] else \
                "used up" if "used up" in r["problem"] else \
                "not here" if not r["installed"] else \
                "signed out" if r["signed_in"] is False else "not ready"  # fmt: skip
            rows.append((key, name, said))
        self.column("agent").fill(rows, choice.chosen()["agent"] or choice.ANY, keep)
        self.fill_models(keep)

    def fill_models(self, keep: bool = False) -> None:
        agent, mine = self.column("agent").here, choice.chosen()
        models = (self.rows or {}).get(agent, {}).get("models", {})
        rows = [(self.DEFAULT, "default", "")] + [(m, m, "") for m in models]
        now = (mine["model"] or self.DEFAULT) if mine["agent"] == agent else ""
        if now and now not in [r[0] for r in rows]:  # a full name, set with `ont use`
            rows.append((now, now, ""))
        name = all_agents.NAMES.get(agent)
        self.column("model").title = f"Model of {name}" if name else ""
        self.column("model").fill([] if agent == choice.ANY else rows, now, keep)
        self.fill_efforts(keep)

    def fill_efforts(self, keep: bool = False) -> None:
        agent, model, mine = self.column("agent").here, self.column("model").here, choice.chosen()
        r = (self.rows or {}).get(agent, {})
        levels = r.get("models", {}).get(model) if model != self.DEFAULT else None
        if levels is None:
            levels = choice.efforts(agent, None) if r.get("installed") else ()
        same = mine["agent"] == agent and (mine["model"] or self.DEFAULT) == model
        rows = [(self.DEFAULT, "default", "")] + [(e, e, "") for e in levels]
        now = (mine["effort"] or self.DEFAULT) if same else ""
        self.column("effort").fill([] if agent == choice.ANY else rows, now, keep)
        self.say()

    def go_rows(self, step: int) -> bool:
        self.column(self.on_).move(step)
        if self.on_ == "agent":
            self.fill_models()
        elif self.on_ == "model":
            self.fill_efforts()
        return True

    def go_side(self, step: int) -> None:
        if self.column("agent").here != choice.ANY:
            at = self.NAMES.index(self.on_) + step
            self.on_ = self.NAMES[min(2, max(0, at))]
            self.light()

    go_tab = go_side

    def go_open(self) -> None:
        column, mine = self.on_, choice.chosen()
        agent, model, effort = (self.column(x).here for x in self.NAMES)
        model, effort = (None if x == self.DEFAULT else x for x in (model, effort))
        if column == "agent" and mine["agent"] == agent:
            model, effort = mine["model"], mine["effort"]
        elif column == "agent":
            model = effort = None
        elif column == "model":
            keep = mine["effort"] if mine["agent"] == agent else None
            effort = keep if keep in choice.efforts(agent, model) else None
        try:
            now = choice.choose(agent, model, effort)
        except all_agents.AgentError as err:
            r = (self.rows or {}).get(agent) or {}
            get = r.get("installed") is False
            self.box.say(f"{r['name']} is not here yet. How to get it is above." if get else
                         sentence(str(err)), WHITE)  # fmt: skip
            return
        self.box.say(self.app.from_now_on(now), WHITE)
        self.fill_agents(keep=True)
        if agent != choice.ANY and column != "effort":
            self.go_side(1)

    def chose(self, now: dict) -> None:
        """It was typed, so the cursor goes there too."""
        self.fill_agents()
        self.box.say(self.app.from_now_on(now), WHITE)

    def say(self) -> None:
        """Under the columns: the plan of the agent the cursor is on, and what it used."""
        agent = self.column("agent").here
        self.query_one(Head).say("who answers", choice.label(choice.chosen()))
        width = self.query_one("#facts").content_size.width or 76
        rows: list[Text] = []

        def add(label: str, words: str, style: str = NORMAL) -> None:
            for i, x in enumerate(wrapped(words, width - 12, style)):
                rows.append(Text(f"{'' if i else label:12}", LABEL) + x)

        if agent == choice.ANY:
            add("", "The first one that is ready answers: Claude, then Codex, then Grok. When a "
                    "plan is used up, the next one goes on.")  # fmt: skip
            if self.rows and not any(r["ready"] for r in self.rows.values()):
                add("", "None of them is ready yet. In another terminal window, type one of these "
                        "and sign in. Then come back here.")  # fmt: skip
                for r in self.rows.values():
                    get = [] if r["installed"] else [all_agents.GET[r["agent"]]]
                    rows += [Text.assemble((f"{'' if i else r['name']:12}", LABEL), (x, WHITE),
                                           no_wrap=True) for i, x in
                             enumerate([*get, r["sign_in_with"]])]  # fmt: skip
        elif self.rows is None:
            add("", "Asking the agents on this computer. This takes a few seconds.", LABEL)
        elif not self.rows[agent]["installed"]:
            r = self.rows[agent]
            add(r["name"], "not on this computer. In another terminal window, type:")
            rows += [Text(f"{'':12}{x}", WHITE, no_wrap=True) for x in
                     (all_agents.GET[agent], r["sign_in_with"])]  # fmt: skip
            add("", f"It then works on your {all_agents.PLANS[agent]} plan. Come back here after.")
        else:
            r = self.rows[agent]
            state_ = f"ready, version {r['version']}" if r["ready"] else r["problem"]
            fix = f". In another terminal window, type: {r['sign_in_with']}" \
                if r["signed_in"] is False else ""  # fmt: skip
            add(r["name"], state_ + fix)
            if r["pays"]:
                add("Pays", f"your {all_agents.PLANS[agent]} plan" if r["pays"] == "plan" else
                    "an API key, billed per use")  # fmt: skip
            for i, w in enumerate(r["limits"] or []):
                left = round(w["left_percent"] / 10)
                again = ""
                if w["starts_over_at"]:
                    back = datetime.fromisoformat(w["starts_over_at"]).timestamp()
                    again = f", starts over {all_agents.clock(back)}"
                bar = (("━" * left, WHITE), ("━" * (10 - left), RULE), "  ") if width > 74 else ()
                rows.append(Text.assemble((f"{'' if i else 'Plan left':12}", LABEL), *bar,
                                          (f"{w['left_percent']}% of the {w['name']}{again}",
                                           NORMAL), no_wrap=True, overflow="ellipsis"))  # fmt: skip
            if r["pays"] == "plan" and not r["limits"]:
                add("Plan left", {"known after its next run": "Claude says it with its next answer"}
                    .get(r["limits_note"], "it did not say"))  # fmt: skip
            add("Used here", choice.total(agent, r["used"]))
            if r["used"]:
                u = r["used"]["last"]
                add("Last run", f"{all_agents.clock(u['at'])}, {u['model'] or 'its own model'}: "
                                f"{choice.tokens(u)}, {u['seconds']:.0f} s")  # fmt: skip
            if not self.has_class("low"):
                rows.append(Text(""))
                add("", "Used here is only what you started from ont. The plan counts everything "
                        "you do with that agent. A token is a piece of a word.", LABEL)  # fmt: skip
        self.query_one("#facts", Static).update(Text("\n").join(rows))


# --- paper trades --------------------------------------------------------------------------------


class Paper(Page):
    """The paper trades, won, lost and still open, with the exit rule of the one that is picked."""

    mover = "DataTable"
    COLUMNS = [("Stock", 7), ("Shares", 8), ("Bought", 13), ("Sold", 13), ("Result", 11),
               ("Return", 8), ("Money", 12)]  # fmt: skip

    def __init__(self):
        super().__init__()
        self.now: dict | None = None

    def compose(self) -> ComposeResult:
        yield Head()
        yield Static(id="news")
        yield Rows()
        yield Static(id="facts")
        yield Box("Say what to buy or sell, or type / for commands")
        yield Foot(("esc", "back"))

    def on_mount(self) -> None:
        super().on_mount()
        self.look()
        self.set_interval(1, self.look)

    def on_resize(self) -> None:
        super().on_resize()
        self.now = None
        self.call_after_refresh(self.look)

    def look(self) -> None:
        app = self.app
        now = views.paper(app.ws, app.paper_news[-3:], app.paper_problems, app.connected or False)
        if now == self.now:
            return
        app.paper_unread = ""
        self.now, t, table = now, now["totals"], self.query_one(Rows)
        self.query_one(Head).say("paper trades", "pretend money, real prices", "", (
            ("Made", plain.money(t["profit_usd"]), WHITE), ("Wins", str(t["wins"]), plain.WIN),
            ("Losses", str(t["losses"]), plain.LOSS), ("Open", str(t["open"]), WHITE),
            ("Open so far", plain.money(t["open_profit_usd"]), WHITE)))  # fmt: skip
        lines = [Text(f"Problem: {p}", plain.LOSS) for p in now["problems"]]
        lines += [Text(n, NORMAL) for n in now["news"]]
        if now["waiting_for_you"]:
            lines.append(Text("A paper trade waits for your yes or no. Type confirm.", WHITE))
        if not now["trades"]:
            first, n = (THERE, 1) if now["connected"] else (CONNECT, 2)
            lines.append(Text(HOW_TO_PAPER.format(first=first, n=n, m=n + 1), NORMAL))
        table.display = bool(now["trades"])
        self.set_class(not now["trades"], "empty")
        news = self.query_one("#news", Static)
        news.display = bool(lines)
        news.update(Text("\n").join(lines))
        shown, rows, row = (
            that_fit(self.COLUMNS, self.app.size.width - 4, ("Shares", "Bought", "Sold", "Money")),
            [],
            table.cursor_row,
        )
        for x in now["trades"]:
            back, made, colour = plain.gain(x)
            cells = {"Stock": Text(x["stock"], WHITE), "Shares": f"{x['shares']:g}",
                     "Bought": plain.day(x["bought"]) if x["bought"] else "",
                     "Sold": plain.day(x["sold"]) if x["sold"] else "",
                     "Result": Text(*plain.SIGNS[x["result"]]),
                     "Return": Text(back, colour, justify="right"),
                     "Money": number(made)}  # fmt: skip
            rows.append([cells[w] for w in shown])
        table.fill([(number(w) if w in ("Return", "Money") else w, dict(self.COLUMNS)[w])
                    for w in shown], rows, row)  # fmt: skip
        self.show(table.cursor_row)

    @on(DataTable.RowHighlighted)
    def moved(self, event: DataTable.RowHighlighted) -> None:
        self.show(event.cursor_row)

    @on(DataTable.RowSelected)
    def clicked(self, event: DataTable.RowSelected) -> None:
        self.show(event.cursor_row)

    def go_open(self) -> None:
        """Enter on a trade writes the sale into the box; the person still has to say yes."""
        if not self.now["trades"]:
            return
        x = self.now["trades"][self.query_one(DataTable).cursor_row]
        if x["result"] not in ("open", "waiting"):
            self.box.say(f"{x['stock']} is sold already.")
            return
        self.box.put(f"{'sell' if x['result'] == 'open' else 'cancel'} {x['stock']}")
        self.box.say("Press enter to write that down. You still say yes or no after that."
                     if x["result"] == "open" else
                     "It is not bought yet. Press enter to call the order off.")  # fmt: skip

    def show(self, row: int) -> None:
        facts = self.query_one("#facts", Static)
        facts.display = bool(self.now["trades"])
        if not facts.display:
            self.query_one(Foot).say(("esc", "back"), ("/", "commands"), ("?", "shortcuts"))
            return
        x = self.now["trades"][min(row, len(self.now["trades"]) - 1)]
        does = {"open": "sells it", "waiting": "calls it off"}.get(x["result"])
        self.query_one(Foot).say(("esc", "back"), ("up/down", "next trade"),
                                 *((("enter", does),) if does else ()), ("/", "commands"),
                                 ("?", "shortcuts"))  # fmt: skip
        rows = []
        if x["problem"]:
            rows.append(("Problem", x["problem"], plain.LOSS))
        if x["buy_price"]:
            rows.append(("Put in", f"{plain.money(x['put_in_usd'], False)}, {x['shares']:g} at "
                                   f"{x['buy_price']:,.2f}", NORMAL))  # fmt: skip
        if x["result"] == "waiting":
            rows.append(("Now", "ordered, not bought yet", NORMAL))
        if x["sell_price"]:
            rows.append(("Sold at", f"{x['sell_price']:,.2f}, {x['why_sold']}", NORMAL))
        elif x["last_price"]:
            rows.append(("Now at", f"{x['last_price']:,.2f}, on the IEX exchange", NORMAL))
        if x["result"] in ("open", "waiting"):
            rules = [plain.exit_rule(e) for e in x["exits"]] or ["None. It stays until you sell."]
            rows += [("Exit rule" if i == 0 else "", r, NORMAL) for i, r in enumerate(rules)]
        if x["benchmark_return"] is not None:
            rows.append(("Market", f"{plain.pct(x['benchmark_return'])} for {paper_trades.MARKET} "
                                   "over the same time", NORMAL))  # fmt: skip
        if x["why"]:
            rows.append(("Why", x["why"], NORMAL))
        facts.update(Text("\n").join(named(rows, 11, self.size.width - 4)))


NO = ("no", "n", "nope", "cancel", "cancel it", "don't", "stop", "never mind", "nevermind")


class Ticket(ModalScreen[None]):
    """One paper trade that is written down, and the person's own yes or no.

    It has a box of its own, so nothing typed to an agent can count as a yes, and it takes no keys
    in its first second, in case the person was in the middle of a word when it came up."""

    BINDINGS = [Binding("escape", "leave", show=False)]
    DEAF_S = 1.0
    QUESTION = "Do this on your paper account? Type yes or no."

    def __init__(self, ticket: dict):
        super().__init__()
        self.ticket, self.answered = ticket, False
        self.does = ticket["says"].partition(": ")[2][:9]  # buy, sell, change, call off

    def compose(self) -> ComposeResult:
        with Vertical(id="ticket"):
            yield Static(Text("Your yes or no", WHITE), id="title")
            with VerticalScroll(id="says", can_focus=False):
                first, _, rest = self.ticket["says"].partition("\n")
                yield Static(Text.assemble((first, WHITE), "\n", (rest, NORMAL)))
            yield Static(id="next")
            yield Box("", bare=True)

    def on_mount(self) -> None:
        self.ask(self.QUESTION)
        self.query_one(Box).aside("esc decides later")
        self.query_one(Line).disabled = True
        self.set_timer(self.DEAF_S, self.listen)

    def on_resize(self) -> None:
        sized(self)
        self.query_one("#says").scroll_home(animate=False)
        self.call_after_refresh(self.hint)

    def hint(self) -> None:
        if not self.answered:
            says = self.query_one("#says")
            more = says.max_scroll_y - says.scroll_y > 0
            self.ask(self.QUESTION + " Page down shows the rest." * more)

    def go_page(self, step: int) -> None:
        self.go_rows(5 * step)

    def go_rows(self, step: int) -> bool:
        self.query_one("#says").scroll_relative(y=step, animate=False)
        self.call_after_refresh(self.hint)
        return True

    def listen(self) -> None:
        self.query_one(Line).disabled = False
        self.query_one(Line).focus()

    def ask(self, words: str) -> None:
        self.query_one("#next", Static).update(Text(words, WHITE))

    @on(Box.Typed)
    def typed(self, event: Box.Typed) -> None:
        event.stop()
        said = event.text.lower().strip(" .!\"'")
        off = self.does == "call off "
        if said in ("yes", *(NO if not off else ("no", "n"))):
            self.answered = True
            self.query_one(Box).display = False
            self.ask("Sending it to your paper account ..." if said == "yes" else "...")
            self.answer(said == "yes")
        elif said in ("quit", "exit", "back", "esc", "later", "salir"):
            self.action_leave()
        elif off and said in ("cancel", "cancel it", "call it off", "y"):
            self.ask("Type the whole word yes to call the order off, or no to leave it as it is.")
        else:
            self.ask("Only the whole word yes, in English, does it. Type yes or no. esc decides "
                     "later.")  # fmt: skip

    @work
    async def answer(self, yes: bool) -> None:
        do = paper_trades.confirm if yes else paper_trades.decline
        app = self.app
        got = await asyncio.to_thread(do, app.ws, self.ticket["ticket"])
        words = here(got.get("says") or f"It did not work: {sentence(got['error'])}")
        app.paper_changed([words], shown=True, keep=yes)
        self.dismiss(None)
        app.call_after_refresh(app.after_ticket, words)

    def action_leave(self) -> None:
        if self.answered:
            return  # it is on its way; the answer is worth a few seconds
        self.dismiss(None)
        self.app.call_after_refresh(self.app.look_around)  # it says over the box that this waits


class Form(Screen[None]):
    """Something to paste, such as the keys of an account: tried at once, and saved if it works."""

    BINDINGS = [Binding("escape", "leave", show=False)]

    def __init__(self, title: str, steps: str, fields: list[str], keep, then=None,
                 hidden: bool = True):  # fmt: skip
        """steps: how to get what goes in the fields; a small window leaves its first lines out.
        keep(*values) returns what to say, or raises. then() goes on after it worked."""
        super().__init__()
        self.title_, self.steps, self.fields = title, steps, fields
        self.keep, self.then, self.done, self.hidden = keep, then, False, hidden
        self.began = 0.0  # when it began to try them; 0: it does not

    def compose(self) -> ComposeResult:
        yield Head()
        with VerticalScroll(id="steps", can_focus=False):
            yield Static(Text(self.steps, NORMAL))
        for i, name in enumerate(self.fields):
            with Horizontal(classes="field"):
                yield Static(Text(name, LABEL), classes="label")
                yield Input(password=self.hidden, id=f"field{i}", select_on_focus=False)
        yield Static(id="next")
        yield Foot(("esc", "back"), ("enter", "goes on"))

    def on_mount(self) -> None:
        self.query_one(Head).say(self.title_, "It is tried first, and saved only if it works.")
        self.query_one("#field0").focus()
        self.set_interval(0.5, self.tick)

    def tick(self) -> None:
        if self.began:
            self.query_one("#next", Static).update(
                busy("trying it", time.monotonic() - self.began, "esc goes back")
            )

    @on(Input.Changed)
    def pasting(self, event: Input.Changed) -> None:
        event.stop()
        if event.value and not self.began and not self.done:
            self.ask("")

    def on_resize(self) -> None:
        sized(self)

    def ask(self, words: str, style: str = WHITE) -> None:
        self.query_one("#next", Static).update(marked(Text(here(words), style)))

    @on(Input.Submitted)
    def typed(self, event: Input.Submitted) -> None:
        event.stop()
        boxes = list(self.query(Input))
        if commands.read(event.value.split()).name in ("back", "quit", "home", "help"):
            event.input.value = ""
            self.action_leave()  # words, not a key
            return
        empty = next((x for x in boxes if not x.value.strip()), None)
        if self.done:
            self.leave_with(self.then)
        elif empty:
            empty.focus()
            if empty is event.input:
                self.ask(f"Paste your {self.fields[boxes.index(empty)]} first, or press esc to go "
                         "back.")  # fmt: skip
        else:
            for x in boxes:
                x.disabled = True
            self.began = time.monotonic()
            self.tick()
            self.try_it([x.value for x in boxes])

    @background
    def try_it(self, values: list[str]) -> None:
        words, fine, wrong = "", False, True
        try:
            words, fine = self.keep(*values), True
        except (DataError, WorkspaceError, PaperError) as err:
            words = sentence(str(err))
            wrong = not isinstance(err, keys.Offline) and "no connection" not in str(err)
        tell_app(self.app, self.tried, here(words), fine, wrong)

    def tried(self, words: str, fine: bool, wrong: bool) -> None:
        """wrong: what was pasted is no good, so it has to be pasted again."""
        if not self.is_attached:
            return
        self.done, self.began = fine, 0.0
        boxes = list(self.query(Input))
        for x in boxes:
            x.disabled = False
            with x.prevent(Input.Changed):
                x.value = "" if not fine and wrong else x.value
        next_ = "Press enter to go on." if fine else "Please paste again." if wrong else \
            "Enter tries again."  # fmt: skip
        self.ask(f"{words} {next_}", WHITE if fine else plain.LOSS)
        if fine:
            self.query_one(Head).say(self.title_, "It works.")
        boxes[-1 if fine else 0].focus()

    def leave_with(self, then) -> None:
        self.app.action_back()
        if then:
            then()

    def action_leave(self) -> None:
        typed = any(x.value for x in self.query(Input)) and not self.done
        self.leave_with(self.then if self.done else None)
        if typed:
            self.app.call_after_refresh(self.app.say, "Nothing was saved.")


# --- the app -------------------------------------------------------------------------------------


class Ontivum(App[int]):
    TITLE = "ontivum"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [Binding("ctrl+c", "stop", show=False, priority=True),
                Binding("ctrl+z", "suspend_process", show=False, priority=True),
                Binding("ctrl+l", "redraw", show=False, priority=True)]  # fmt: skip
    CSS_PATH = "app.tcss"

    def __init__(self, run: str | None = None, ws: Workspace | None = None,
                 only_warn: bool = False, line: str | None = None):  # fmt: skip
        """run: open its trades. line: what to do at once, as if it was typed."""
        super().__init__()
        self.only_warn, self.line = only_warn, line
        self.ws, self.first_run = ws or Workspace(), run
        self.started: list[asyncio.subprocess.Process] = []
        self.first: Screen | None = None  # esc on it leaves, when `ont trades` opened it
        self.typed_file = self.ws.home / "typed.jsonl"
        self.history = self.typed_before()
        self.at, self.draft = len(self.history), ""
        self.pressed = 0.0  # when ctrl+c was pressed last with nothing to stop
        self.keeps = False  # a page that opens now leaves the one before it in place
        self.hushed: set[str] = set()  # agents the person stopped: no news when they are done
        self.insisted = ""  # what to ask the assistant when it is entered once more
        self.page: Output | None = None  # the newest one
        self.chat: Agents | None = None
        self.shown: set[str] = set()  # tickets the person has seen
        self.connected: bool | None = None  # to the paper account; None until it was looked up
        self.paper_news: list[str] = []
        self.paper_problems: list[str] = []
        self.about_agents: dict[str, dict] | None = None  # as they last said it
        self.going: list[dict] = []  # the runs at work a moment ago
        self.ended: str | None = None  # a team that was done while the person was somewhere else
        self.paper_unread = ""  # news about a paper trade that the person has not seen
        self.suggested = ""  # the line that "did you mean" was about
        self.looking = ""  # the stock whose ticket is being written

    def get_default_screen(self) -> Screen:
        return Home()

    def on_mount(self) -> None:
        if must_warn(self.ws):
            self.push_screen(Warn(), self.warned)
        else:
            self.begin()

    def warned(self, yes: bool | None) -> None:
        if yes:
            accept(self.ws)
            self.exit(0) if self.only_warn else self.begin()
        else:
            self.exit(1)

    def begin(self) -> None:
        if self.first_run:
            self.first = Deck(self.first_run)
            self.push_screen(self.first)
        self.shown = {t["ticket"] for t in paper_trades.waiting(self.ws)}
        self.going = talk.going_on(self.ws)
        self.set_interval(1, self.look_around)
        self.set_interval(60, self.sync_paper)
        self.learn()
        self.sync_paper()
        if self.line:
            if not self.line.startswith("/"):
                self.remember(self.line)
            self.call_after_refresh(self.do, self.line)

    @background
    def learn(self) -> None:
        """What takes a moment to find out, looked up while the person reads the first screen."""
        try:
            keys.load()
        except PaperError:
            pass  # said when a key is needed
        self.connected = PaperAccount().connected()
        if not self.is_headless:
            got = {r["agent"]: r for r in views.agents(self.ws)["agents"]}
            self.about_agents = self.about_agents or got

    @property
    def said_something(self) -> bool:
        return self.chat is not None and self.chat.run_id is not None

    # what goes on where the person does not look

    def look_around(self) -> None:
        """Once a second."""
        before, self.going = self.going, talk.going_on(self.ws)
        still, now = {r["run"] for r in self.going}, self.screen
        for r in before:
            if r["run"] not in still and r["what"] != "ask" and r["run"] not in self.hushed:
                self.ended = r["run"]
        if isinstance(now, Agents) and self.ended == now.run_id:
            self.ended = None
        if isinstance(now, Page):
            now.tell()
        if not isinstance(now, ModalScreen | Form | Warn):
            self.look_for_tickets()

    def places(self) -> list[tuple[Screen | str, str]]:
        """What the person can't see now and may want to, the most urgent first: where it is (a
        screen, or the id of a run) and what to say about it."""
        now, out = self.screen, []
        if (chat := self.chat) and chat is not now:
            if chat.working:
                out.append((chat, "The assistant is working on your answer"))
            elif chat.unread:
                out.append((chat, "The answer is ready"))
        shown = now.run_id if isinstance(now, Agents) else None
        for r in self.going:
            if r["what"] != "ask" and r["run"] != shown:
                out.append((r["run"], "Agents are still at work"))
        if self.ended:
            out.append((self.ended, "The agents are done"))
        if (page := self.page) and page is not now:
            if page.going:
                out.append((page, f"{page.title_} is still running"))
            elif page.unread:
                out.append((page, f"{page.title_} is done"))
        return out

    def another(self) -> str:
        """What to do when the plan of whoever answers is used up."""
        now = choice.chosen()["agent"]
        ready = [a for a, r in (self.about_agents or {}).items() if r["ready"] and a != now]
        if now and ready:
            return (f"{all_agents.NAMES[ready[0]]} is ready: type agents {ready[0]}, or agents any "
                    "for whoever is, and try again.")  # fmt: skip
        return (
            "Try again, and another one that is ready takes over."
            if len(ready) > 1
            else "Try again when it starts over. The rest works without it: test, trades, history."
        )

    def on_paper(self) -> str:
        """What stands at Alpaca, for the first screen and for who leaves."""
        now = [t["result"] for t in paper_trades.trades(self.ws)]
        said = [f"{n} paper {what}{'' if n == 1 else 's'} {does}" for n, what, does in (
            (now.count("waiting"), "order", "waiting at Alpaca"),
            (now.count("open"), "trade", "open")) if n]  # fmt: skip
        return " and ".join(said)

    def elsewhere(self) -> Text | None:
        """One line about that, for the screen the person is on."""
        if tickets := paper_trades.waiting(self.ws):
            t = tickets[0]
            what = {"buy": f"Nothing is ordered yet: buying {t['stock']}",
                    "exits": f"The rule of {t['stock']} is not changed yet: it"}.get(
                        t["kind"], f"{t['stock']} is not sold yet: that")  # fmt: skip
            if "call off" in t["says"][:40]:
                what = f"The order for {t['stock']} is still on: calling it off"
            return note(f"{what} waits for your yes or no", "confirm")
        if self.paper_unread:
            return note(self.paper_unread, "paper", " to see it")
        found = self.places()
        return note(found[0][1], "watch", " to see it") if found else None

    # paper trades: only the person's own yes, typed in the Ticket screen, places one

    def look_for_tickets(self) -> None:
        new = [t for t in paper_trades.waiting(self.ws) if t["ticket"] not in self.shown]
        if new:
            self.show_ticket(new[-1])

    def show_ticket(self, ticket: dict) -> None:
        self.shown.add(ticket["ticket"])
        self.push_screen(Ticket(ticket))

    @background
    def sync_paper(self) -> None:
        """Ask Alpaca what changed. It sends nothing when no paper trade is open."""
        got = paper_trades.sync(self.ws)
        problems = got.get("problems", []) + ([got["error"]] if "error" in got else [])
        tell_app(self, self.paper_changed, got.get("says", []), [here(p) for p in problems])

    def paper_changed(self, news: list[str], problems: list[str] | None = None,
                      shown: bool = False, keep: bool = True) -> None:  # fmt: skip
        """Keep it for the paper screen, and say it where the person is now."""
        problems = self.paper_problems if problems is None else problems
        fresh = [*news, *(p for p in problems if p not in self.paper_problems)]
        if fresh and not shown and not isinstance(self.screen, Paper):
            self.paper_unread = fresh[-1]
        if keep and news:  # what was said before about the same stock is out of date
            about = {w for w in " ".join(news).replace(",", " ").replace(".", " ").split()
                     if commands.is_stock(w) and len(w) > 1}  # fmt: skip
            self.paper_news = [
                n
                for n in self.paper_news
                if not about & set(n.replace(",", " ").replace(".", " ").split())
            ]
            self.paper_news += news
        self.paper_problems = problems
        if news and self.chat and self.chat.run_id:
            talk.add_news(self.ws, self.chat.run_id, " ".join(news))

    def after_ticket(self, words: str) -> None:
        """Say how it went, once: the conversation and the paper screen show it themselves."""
        now = self.screen
        if isinstance(now, Paper):
            now.look()
        elif now is not self.chat or not self.chat.run_id:
            self.say(words, WHITE)
        self.look_around()

    # what was typed before

    def typed_before(self) -> list[str]:
        try:
            lines = self.typed_file.read_text().splitlines()[-KEPT:]
            return [json.loads(x)["typed"] for x in lines]
        except (OSError, ValueError, KeyError, TypeError):
            return []

    def remember(self, text: str) -> bool:
        """Keep a typed line for the up arrow. False for one with a key in it: that is not kept."""
        if commands.secret(text):
            return False
        if text and self.history[-1:] != [text]:
            self.history.append(text)
            append_line(self.typed_file, dict(typed=text))
        self.at, self.draft = len(self.history), ""
        return True

    def recall(self, field: Line, step: int) -> None:
        if self.at == len(self.history):
            self.draft = field.value
        self.at = min(len(self.history), max(0, self.at + step))
        text = self.history[self.at] if self.at < len(self.history) else self.draft
        field.box.meant = text  # it is there to be read again, so no menu opens over it
        field.box.put(text)

    def _fatal_error(self) -> None:
        """One sentence and a file. Textual would print code and the values in it."""
        self.bell()
        self._exit_renderables.append(Text(write_down(self.ws, self._exception)))
        self._close_messages_no_wait()

    # programs started from here; each has its own process group, so its agents stop with it

    async def start(self, args: list[str], out, width: int = 96) -> asyncio.subprocess.Process:
        env = os.environ | dict(FORCE_COLOR="1", PYTHONUNBUFFERED="1", COLUMNS=str(width),
                                ONT_INSIDE="1", FIRM_ENGINE_HOME=str(self.ws.home))  # fmt: skip
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-P", "-m", "ontivum", *args,  # -P: never code from this folder
            stdin=asyncio.subprocess.DEVNULL, stdout=out,
            stderr=asyncio.subprocess.STDOUT, env=env, start_new_session=True)  # fmt: skip
        self.started.append(proc)
        return proc

    @property
    def running(self) -> list[asyncio.subprocess.Process]:
        return [p for p in self.started if p.returncode is None]

    # going places

    def say(self, words: str, style: str = LABEL) -> None:
        """A word next to the box the person is typing in."""
        box = self.screen.query(Box)
        box.first().say(words, style) if box else self.notify(words, markup=False)

    def action_back(self) -> None:
        top = self.screen
        if top is self.first:
            self.exit(0)
        elif len(self.screen_stack) > 1:
            self.pop_screen()
            if isinstance(top, Output) and not top.going and self.is_screen_installed(top):
                self.uninstall_screen(top)  # it was read; while it is going, watch leads back
                top.remove()
        else:
            self.say("Type quit, or press ctrl+c twice, to leave.")

    def switch_to(self, screen: Screen) -> None:
        while self.screen is not screen:
            self.pop_screen()

    def go_to(self, screen: Screen) -> None:
        """Show a screen: where it is already open, or on top."""
        if screen in self.screen_stack:
            self.switch_to(screen)
        else:
            self.push_screen(screen)

    def action_redraw(self) -> None:
        self.refresh(layout=True)

    def action_help(self) -> None:
        if not isinstance(self.screen, Help):
            self.open(Help())

    def open(self, page: Output) -> None:
        """A page takes the place of the page before it, so esc leads to where the person was."""
        if isinstance(self.screen, Output) and len(self.screen_stack) > 1 and not self.keeps:
            self.action_back()
        self.push_screen(page)

    def run_page(self, args: list[str], title: str | None = None, then=None) -> None:
        """Run a command and show what it prints. then: what to do after it worked."""
        page = Output(title or " ".join(args).replace("_", " "))
        page.args, page.then = args, then
        self.page = page
        self.install_screen(page, f"page{len(self.started)}-{time.monotonic()}")
        self.open(page)

    # what was typed

    @on(Box.Typed)
    def typed(self, event: Box.Typed) -> None:
        self.do(event.text)

    def do(self, text: str) -> None:
        """Run what was typed: a command, a message to agents at work, or a question."""
        forced = text.startswith("/")
        try:
            words = shlex.split(text.removeprefix("/"))
        except ValueError:  # an apostrophe in a normal sentence
            words = text.removeprefix("/").split()
        if not words:
            return
        line, now, insisted = commands.read(words, forced), self.screen, self.insisted == text
        suggested, self.suggested, self.insisted = self.suggested, "", ""
        asked = isinstance(now, Agents) and now.asks
        answer = text.lower().strip(" .!") in ("yes", "y", "no", "n", "ok") and not asked
        if suggested and text.lower().strip(" .!") in ("yes", "y", "ok"):
            self.do(suggested)  # it asked "did you mean"; a purchase still gets its own question
        elif answer and self.looking:
            self.say(f"The trade in {self.looking} is still being written down. Read it first, "
                     "then answer.", WHITE)  # fmt: skip
        elif answer and paper_trades.waiting(self.ws):
            self.do_confirm(line)  # nothing but the ticket's own box takes a yes
        elif commands.elsewhere(text):
            self.back_to_box(text, "Type that in another terminal window, not here. Then come back "
                                   "and ask again.")  # fmt: skip
        elif isinstance(now, Pick) and not line.name and len(words) <= 3 and (
                len(words) == 1 or choice.names(words[0])):  # fmt: skip
            self.choose("use", words)
        elif line.name:
            getattr(self, f"do_{line.name}", self.do_any)(line)
        elif forced and (line.hint or len(words) < 3):
            meant = " ".join([f"/{line.hint}", *text.split(None, 1)[1:]]) if line.hint else ""
            self.back_to_box(text, f"There is no command /{line.typed}. " + (
                f"Did you mean {meant}? Enter runs it." if meant else "Type / to see them all."),
                meant)  # fmt: skip
        elif line.hint and not insisted:
            meant = " ".join([line.hint, *text.split(None, 1)[1:]])
            self.insisted = text  # typed once more, it is meant as it is
            self.back_to_box(text, f"Did you mean {meant}? Enter runs it.", meant)
        elif forced:  # /what is momentum?
            self.ask(text.removeprefix("/"))
        elif text.startswith("@"):
            self.do_tell(commands.Line("tell", tuple(text.split())))
        elif isinstance(now, Agents) and now.working:
            now.send(text)
        else:
            self.ask(text)

    def back_to_box(self, text: str, words: str, meant: str = "", wrong: bool = True) -> None:
        """The person gets their line back, with what is wrong with it. meant: the line they
        probably wanted, for enter to run."""
        box, text = self.screen.query_one(Box), meant or text
        box.meant = text  # so that no menu opens over it
        box.put(text)
        self.suggested = meant

        def after() -> None:
            box.meant = meant
            box.say(words, WHITE, stays=not wrong)
            if wrong:
                box.line.select_all()  # the next letter begins a new line

        self.call_after_refresh(after)

    def do_any(self, line: commands.Line) -> None:
        self.run_page([line.name, *line.rest])

    def do_quit(self, line: commands.Line) -> None:
        self.leave()

    def do_runs(self, line: commands.Line) -> None:
        if line.rest and line.rest[0][0] != "-":
            line = commands.Line("runs", (), line.typed)
            self.call_after_refresh(self.say, "Tab sorts them. Enter opens one.")
        if line.rest:
            self.do_any(line)
        elif self.no_tests_yet(line):
            pass
        elif not isinstance(self.screen, Tests):
            self.push_screen(Tests())

    def do_back(self, line: commands.Line) -> None:
        self.action_back()

    def do_help(self, line: commands.Line) -> None:
        name = commands.OTHER.get(line.rest[0].lower(), line.rest[0].lower()) if line.rest else ""
        if name and name not in commands.BY_NAME:
            close = commands.near(name)
            self.back_to_box(f"help {name}", f"There is no command {name}. " + (
                f"Did you mean {close}? Enter opens its help." if close else
                "Type help to see them all."), f"help {close}" if close else "")  # fmt: skip
        elif name:
            about = commands.BY_NAME[name].what
            page = Output(f"help {name}", about[0].upper() + about[1:] + ".")
            page.offers = commands.HOW.get(name) or ((name, "takes nothing more"),)
            self.open(page)
        else:
            self.action_help()

    def do_home(self, line: commands.Line) -> None:
        while len(self.screen_stack) > 1:
            self.pop_screen()

    def do_watch(self, line: commands.Line) -> None:
        """The agents at work, or else a page that is still being written, or the last run."""
        found, run = self.places(), talk.newest(self.ws)
        if found and isinstance(found[0][0], Screen):
            self.go_to(found[0][0])
            return
        if found:
            run = found[0][0]
        if run is None:
            self.say("No agents have run yet. Type team to start them, or just ask something.")
        elif self.chat and self.chat.run_id == run:
            self.go_to(self.chat)
        elif isinstance(self.screen, Agents) and self.screen.run_id == run:
            self.say("You are looking at it.")
        else:
            mine = next((s for s in self.screen_stack if isinstance(s, Agents)
                         and s.run_id == run), None)  # fmt: skip
            self.go_to(mine or Agents(run))

    # questions

    def ask(self, text: str) -> None:
        if self.chat is None:
            self.open_chat(None)
            self.chat.first_question = text
        elif self.chat.working:
            self.go_to(self.chat)
            self.chat.send(text)
        else:
            self.go_to(self.chat)
            self.chat.answer(text)

    def open_chat(self, run: str | None) -> None:
        self.chat = Agents(run)
        self.install_screen(self.chat, f"chat{time.monotonic()}")  # it goes on when esc leaves it
        self.push_screen(self.chat)

    def do_new(self, line: commands.Line) -> None:
        if self.chat and self.chat.working:
            self.chat.halt()
        self.do_home(line)
        self.forget_chat()
        self.say("A new conversation. The last one is still there: type resume.")

    def forget_chat(self) -> None:
        if self.chat:
            self.uninstall_screen(self.chat)
            self.chat.remove()
        self.chat = None

    def do_resume(self, line: commands.Line) -> None:
        old = talk.conversations(self.ws)
        if not old:
            self.say("There is no earlier conversation yet. Ask something to start one.")
            return
        if self.chat and self.chat.working:
            self.say("The assistant is still answering. Type watch to see it.", WHITE)
            return

        def go_on(run: str | None) -> None:
            if run and self.chat and self.chat.run_id == run:
                self.go_to(self.chat)
            elif run:
                self.do_home(line)
                self.forget_chat()
                self.open_chat(run)

        if line.rest and line.rest[0].isdigit() and 0 < int(line.rest[0]) <= len(old):
            go_on(old[int(line.rest[0]) - 1]["run"])
            return
        rows = []
        for c in old[:30]:
            when = plain.ago(datetime.fromtimestamp(c["at"], UTC).isoformat())
            asked = " ".join(c["began"].split())
            asked = asked if len(asked) < 44 else asked[:43].rstrip() + "…"
            rows.append((c["run"], asked, f"{when}, {plain.count(c['questions'], 'question')}"))
        self.push_screen(Ask("Go on with which conversation?", rows), go_on)

    def do_tell(self, line: commands.Line) -> None:
        """A message to one agent of the team that is at work, from any screen."""
        going = [r for r in talk.going_on(self.ws) if r["what"] != "blind"]
        text = " ".join(line.rest)
        if not going:
            self.say("No agents are at work, so nobody gets that. Type team to start them.", WHITE)
            return
        if not (isinstance(self.screen, Agents) and self.screen.working):
            self.do_watch(line)
        self.call_after_refresh(lambda: self.screen.send(text))

    # who answers

    def do_agents(self, line: commands.Line) -> None:
        if line.rest:
            self.choose(line.typed, list(line.rest))
        elif not isinstance(self.screen, Pick):
            self.open_pick(line.typed)

    def open_pick(self, column: str = "agent") -> None:
        self.push_screen(Pick(column.removesuffix("s")))

    @background
    def choose(self, typed: str, words: list[str]) -> None:
        """`model opus`, `effort high` or `use claude opus high`, said and done in one line."""
        tell_app(self, self.say, "Asking the agents what they offer ...")
        now, alone = choice.chosen(), ""
        if now["agent"] is None and words[0].lower() not in (*all_agents.NAMES, choice.ANY):
            word = words[0].lower()
            owner = next((a for a in all_agents.NAMES if word in choice.offers(a)), None)
            ready = [r["agent"] for r in (self.about_agents or {}).values() if r["ready"]]
            here_ = [a for a in all_agents.NAMES if shutil.which(a)]
            words = [owner or next(iter([*ready, *here_]), "claude"), *words]
            alone = " Nobody takes over when its plan runs out: agents any brings that back."
        agent = words[0].lower() if words[0].lower() in all_agents.NAMES else now["agent"]
        try:
            if typed == "effort":
                levels = choice.efforts(agent, now["model"] if now["agent"] == agent else None)
                if words[-1].lower() not in levels:
                    raise all_agents.AgentError(
                        f"the effort can be {', '.join(levels)}" if levels else
                        f"{all_agents.NAMES[agent]} takes no effort level here")  # fmt: skip
            got = choice.read(words)
        except all_agents.AgentError as err:
            tell_app(self, self.say, here(sentence(str(err))), WHITE)
            return
        if isinstance(self.screen, Pick):
            tell_app(self, self.screen.chose, got)
        else:
            tell_app(self, self.say, self.from_now_on(got) + alone, WHITE)

    def from_now_on(self, now: dict) -> str:
        r = (self.about_agents or {}).get(now["agent"]) or {}
        fix = f" It is not signed in: type {r['sign_in_with']} in another window." \
            if r.get("signed_in") is False else ""  # fmt: skip
        return f"From now on: {choice.label(now)}.{fix}"

    # tests and trades

    def need_prices(self, then) -> None:
        """Do something that needs prices, after getting some if there are none."""
        if self.ws.datasets():
            then()
            return

        def got(what: str | None) -> None:
            if what == "demo":
                self.run_page(["demo"], "made-up prices first, then yours", then=then)
            elif what == "stocks":
                self.start_line(f"stocks {STARTERS}", "Enter takes these. More stocks make a "
                                                      "better test.")  # fmt: skip

        self.push_screen(Ask("There are no prices to test on yet. Where should they come from?", [
            ("demo", "Make some up", "to see how it works, with nothing to sign up for"),
            ("stocks", "Download real ones", "needs a free key from twelvedata.com"),
        ]), got)  # fmt: skip

    def start_line(self, text: str, words: str) -> None:
        """Begin a line for the person and say what is still missing."""
        self.call_after_refresh(self.back_to_box, text, words, wrong=False)

    def which_idea(self, command: str, title: str, near: str = "") -> None:
        """near: a word that may be one of them, written wrong."""

        def got(idea: str | None) -> None:
            if idea:
                self.need_prices(lambda: self.run_page([command, idea]))

        rows = [(i, plain.name(i), commands.in_words(i)) for i in commands.IDEAS
                if "series" not in commands.IDEAS[i].params]  # fmt: skip
        close = commands.near(near, [i.split("_")[0] for i, *_ in rows], 0.6) if near else None
        at = next((n for n, (i, *_) in enumerate(rows) if close and i.startswith(close)), 0)
        self.push_screen(Ask(title, rows, "Something else in mind? Go back and say it in your own "
                             "words.", at=at), got)  # fmt: skip

    def do_test(self, line: commands.Line) -> None:
        title = {"test": "Which idea do you want to test?",
                 "screen": "Stocks that match which idea?"}[line.name]  # fmt: skip
        idea, rest = commands.idea_name(line.rest)
        if any(w[0] == "-" for w in line.rest):
            self.do_any(line)
        elif idea and (wrong := not_a_setting(rest)):
            self.back_to_box(f"{line.name} {plain.name(idea)}", wrong, wrong=False)
        elif idea:
            self.need_prices(lambda: self.run_page([line.name, idea, *rest]))
        elif line.rest:
            self.which_idea(line.name, f"{line.rest[0]} is not an idea. {title}", line.rest[0])
        else:
            self.which_idea(line.name, title)

    do_screen = do_test

    def do_trades(self, line: commands.Line) -> None:
        if any(w.startswith("-") for w in line.rest):
            self.do_any(line)
            return
        words = " ".join(line.rest)
        idea = commands.idea_name(line.rest)[0] or words or None
        stock = None
        if self.no_tests_yet(line):
            return
        if self.page:
            self.page.unread = False  # what it was for shows now
        try:
            if words and commands.ticker(words) in self.traded():
                stock = commands.ticker(words)
                run = self.traded()[stock]
            else:
                run = views.find_run(self.ws, idea)["run"]
        except WorkspaceError as err:
            self.say(here(str(err)), WHITE)
            return
        if isinstance(self.screen, Deck):
            self.pop_screen()
        self.push_screen(Deck(run, stock))

    def no_tests_yet(self, line: commands.Line) -> bool:
        """True when there is nothing to list, after offering what there is to do about it."""
        if self.ws.runs():
            return False
        if self.page and self.page.going:
            self.say(f"{self.page.title_} is still running. Type {line.name} when it is done.")
        elif line.name == "trades" and paper_trades.trades(self.ws):
            self.do_paper(line)
            self.call_after_refresh(self.say, "These are your paper trades. No idea was tested "
                                    "yet: type test for that.")  # fmt: skip
        else:
            self.which_idea("test", "Nothing was tested yet. Which idea do you want to try?")
        return True

    def traded(self) -> dict[str, str]:
        """Each stock with the newest test that traded it."""
        out: dict[str, str] = {}
        for r in self.ws.runs()[:10]:
            for t in views.trades(self.ws, r)["trades"]:
                out.setdefault(t["stock"], r["run"])
        return out

    def do_history(self, line: commands.Line) -> None:
        if not line.rest:  # the menu offers some
            self.call_after_refresh(self.screen.query_one(Box).put, "/history ")
            self.call_after_refresh(self.say, "Pick one, or type its name or ticker.")
            return
        stocks = [commands.ticker(w) if w[0] != "-" else w for w in line.rest]
        go = functools.partial(self.run_page, ["history", *stocks])
        saved = {s for d in self.ws.datasets() for s in d["symbols"]}
        if self.connected is not False or os.environ.get(keys.NAME) or set(stocks) <= saved:
            go()
            return

        def got(what: str | None) -> None:
            if what == "account":
                self.connect(go)
            elif what == "key":
                self.do_key(line, go)

        names = " and ".join(stocks)
        self.push_screen(Ask(f"Where should the prices of {names} come from?", [
            ("account", "An Alpaca paper account", "free, prices since 2016, and you can practise "
                                                   "trading"),
            ("key", "A Twelve Data key", "free, up to 19 years, and you can test ideas on them"),
        ], "Real prices need one of these. Setting it up takes a few minutes, once."),
            got)  # fmt: skip

    def do_stocks(self, line: commands.Line) -> None:
        tickers = [commands.ticker(w) if w.lower() in commands.COMPANIES else w for w in line.rest]
        go = functools.partial(self.run_page, ["stocks", *tickers])
        if "--insiders" in line.rest and os.environ.get(keys.NAME) \
                and not os.environ.get(keys.CONTACT):  # fmt: skip
            self.push_screen(Form("insider purchases", keys.WHY_CONTACT, ["Name, email"],
                                  keys.save_contact, go, hidden=False))  # fmt: skip
            return
        if not line.rest:
            self.start_line("stocks ", "Which ones? Type their tickers, such as AAPL MSFT.")
        elif os.environ.get(keys.NAME) or "--help" in line.rest:
            go()
        else:
            self.do_key(line, go)

    def once_more(self):
        """What to do again after a key was saved: the look at a stock that needed one."""
        now = self.screen
        if isinstance(now, Output) and now.args[:1] == ["history"]:
            return functools.partial(self.run_page, now.args)
        return None

    def do_key(self, line: commands.Line, then=None) -> None:
        then = then or self.once_more()
        self.push_screen(Form(
            "a key for real prices",
            f"{keys.WHAT_FOR}\n\n1. {keys.ABOUT}\n2. Paste it here.",
            ["API key"], keys.save, then))  # fmt: skip

    def do_team(self, line: commands.Line) -> None:
        if {"-h", "--help"} & set(line.rest):
            self.do_any(line)
            return
        if any(r["what"] == line.name for r in talk.going_on(self.ws)):
            self.do_watch(line)
            self.call_after_refresh(self.say, "They are at work already. ctrl+c stops them.")
            return

        def go() -> None:
            if isinstance(self.screen, Agents) and self.screen is not self.chat:
                self.pop_screen()
            screen, self.ended = Agents(), None
            screen.args = [line.name, *line.rest]
            self.push_screen(screen)

        self.need_prices(go)

    def do_blind(self, line: commands.Line) -> None:
        def go(got: str | None) -> None:
            if got == "go":
                self.do_team(line)

        if line.rest or any(r["what"] == "blind" for r in talk.going_on(self.ws)):
            self.do_team(line)
        else:
            n = blind.runs_needed(2)
            self.push_screen(Ask("Start the blind test?", [
                ("go", "Start it"), ("no", "Not now")],
                f"Agents guess what old charts did next, without the names. That takes {n} short "
                "runs, a while, and a good part of your plan."), go)  # fmt: skip

    # paper trades

    def do_paper(self, line: commands.Line) -> None:
        if not isinstance(self.screen, Paper):
            self.push_screen(Paper())
        self.sync_paper()

    def do_account(self, line: commands.Line) -> None:
        self.connect(self.once_more() or (lambda: self.do_paper(line)))

    def connect(self, then, first: str = "") -> None:
        """first: what has to wait until there is an account."""

        def keep(key: str, secret: str) -> str:
            words = paper_command.connect_with(key, secret)
            self.connected = True
            return words

        self.push_screen(Form(
            "your paper account",
            (f"{first} waits until this is done. Nothing is ordered yet.\n\n" if first else "") +
            "Practise with pretend money and real prices, on a free account at Alpaca.\n\n"
            "1. Make an account at alpaca.markets and switch to Paper.\n"
            "2. Make API keys there. You get a key ID and a secret key.\n"
            "3. Paste both here. They go into your Mac's Keychain and nowhere else.",
            ["Key ID", "Secret key"], keep, then))  # fmt: skip

    def do_confirm(self, line: commands.Line) -> None:
        found = paper_trades.waiting(self.ws)
        self.show_ticket(found[0]) if found else self.say(
            "No paper trade waits for your yes. To write one down, type for example buy 5 AAPL."
        )

    def do_buy(self, line: commands.Line) -> None:
        """Writes the ticket. Buying needs the person's yes on it, like any other paper trade."""
        typed = " ".join(["buy", *line.rest])
        wanted = commands.purchase(typed)
        if not line.rest:
            self.start_line("buy ", "What, and how many shares? Such as: buy 5 AAPL")
        elif wanted is None:
            self.back_to_box(typed, "Of which stock? Such as: buy 5 AAPL"
                             if commands.no_stock(typed) else
                             "Write it like this: buy 5 AAPL and sell at 20% profit, or at "
                             "10% loss.", wrong=False)  # fmt: skip
        elif len(wanted) < 3:
            self.back_to_box(typed, f"How many shares? Such as: buy 5 {wanted['stock']}",
                             wrong=False)  # fmt: skip
        elif self.connected is False:
            self.connect(lambda: self.write_ticket(typed, wanted),
                         f"Buying {wanted['stock']}")  # fmt: skip
        else:
            self.write_ticket(typed, wanted)

    def write_ticket(self, typed: str, wanted: dict) -> None:
        self.looking = wanted["stock"]
        self.say(f"Looking up {wanted['stock']} ...")
        self.prepare(typed, wanted)

    @background
    def prepare(self, typed: str, wanted: dict) -> None:
        got, words = None, ""
        try:
            got = ticket_to_buy(self.ws, wanted)
        except (PaperError, WorkspaceError) as err:
            words = here(sentence(str(err)))
        tell_app(self, self.prepared, typed, got, words)

    def prepared(self, typed: str, got: dict | None, words: str) -> None:
        self.wanted, self.looking = self.looking, ""
        if got:
            self.say("")
            self.show_ticket(got)
        elif self.screen.query(Box) and not self.screen.query_one(Line).value:
            right = re.search(r"Did you mean ([A-Z.]+)\?$", words)
            fixed = " ".join(right[1] if commands.ticker(w) == self.wanted else w
                             for w in typed.split()) if right else ""  # fmt: skip
            self.back_to_box(typed, words + f" Enter takes {right and right[1]}." * bool(fixed),
                             fixed)  # fmt: skip
        else:
            self.say(words, WHITE)

    def do_sell(self, line: commands.Line) -> None:
        """Writes the ticket; the person says yes or no to it like to any other."""
        live = [t for t in paper_trades.trades(self.ws) if t["result"] in ("open", "waiting")]

        def go(*words: str | None) -> None:
            if words[0] is None:
                return
            try:
                got = ticket_to_sell(self.ws, list(words))
            except (PaperError, WorkspaceError) as err:
                self.say(here(sentence(str(err))), WHITE)
            else:
                self.show_ticket(got)

        if not live:
            self.say("You have no open paper trades. Type paper to see the old ones.")
        elif commands.one_stock(line.rest) or any(
            f(" ".join(["sell", *line.rest])) for f in (commands.new_rules, commands.some_of)
        ):
            go(*line.rest)
        else:
            self.push_screen(Ask("Which one?", [
                (t["stock"], t["stock"], "ordered, not bought yet" if t["result"] == "waiting" else
                 f"{t['shares']:g} shares, {plain.money(t['money_usd'] or 0)} so far")
                for t in live]), go)  # fmt: skip

    # stopping

    def do_stop(self, line: commands.Line) -> None:
        now = self.screen
        mine = now if isinstance(now, Agents) and now.working else self.chat
        going = talk.going_on(self.ws)
        if line.rest and going and line.rest[0].lower() not in commands.EVERYONE:
            names = [a["name"] for a in talk.follow(self.ws, going[0]["run"])["agents"]]
            name = line.rest[0].lstrip("@")
            if name in names:
                talk.stop(self.ws, name, going[0]["run"])
                self.say(f"{name} stops after the step it is on.")
            else:
                self.say(f"There is no agent called {name}. At work: {', '.join(names)}.", WHITE)
        elif isinstance(now, Output) and now.going:
            now.halt()
        elif mine and mine.working:
            mine.halt()
            self.say("Stopped.")
        elif going:
            talk.halted(self.ws, going[0]["run"])
            self.hushed.add(going[0]["run"])
            interrupt(going[0]["pid"])
            self.say("Stopped.")
        elif self.page and self.page.going:
            self.page.halt()
            self.say("Stopped.")
        else:
            self.say("Nothing is running.")

    def action_stop(self, key: str = "ctrl+c") -> None:
        """ctrl+c: copy what is marked, else clear the box, else stop what runs here. With nothing
        of that it leaves, but only when it is pressed twice. ctrl+d only does the last part."""
        now = self.screen
        if marked := now.get_selected_text():
            self.copy(marked)
            now.clear_selection()
            self.say("Copied.")
            return
        if isinstance(now, Warn | Ticket | Form):
            now.action_leave()
            return
        if isinstance(now, Ask):
            now.dismiss(now.again)
            return
        box = now.query_one(Box)
        if box.line.value or box.menu.rows:
            box.clear()
        elif key == "ctrl+c" and isinstance(now, Agents) and now.working:
            if now.chatting or now.stopped or not now.names():
                now.halt()
                now.look()
            else:
                self.ask_whom_to_stop(now)
        elif key == "ctrl+c" and isinstance(now, Output) and now.going:
            now.halt()
        elif time.monotonic() - self.pressed < TWICE_S:
            self.quit()
        else:
            self.pressed = time.monotonic()
            words = f"Press {key} again to leave."
            if self.running:
                words += " That stops what is still running."
            box.say(words, WHITE)
            self.set_timer(TWICE_S, lambda: box.is_mounted and box.said == words and box.say(""))

    def copy(self, text: str) -> None:
        self.copy_to_clipboard(text)
        if shutil.which("pbcopy"):  # the Mac's own Terminal does not take it from a program
            subprocess.run(["pbcopy"], input=text, text=True, check=False)

    def leave(self) -> None:
        if self.running:
            what = "The assistant is still answering." if self.chat and self.chat.working else \
                f"{self.page.title_} is still running." if self.page and self.page.going else \
                "The agents are still working."  # fmt: skip
            self.push_screen(Ask(what, [
                ("stop", "Stop it and leave"), ("stay", "Stay here")], again="stop"),
                lambda got: self.quit() if got == "stop" else None)  # fmt: skip
        else:
            self.exit(0)

    def do_copy(self, line: commands.Line) -> None:
        """The last answer, or else what the screen says."""
        now = self.screen
        if isinstance(now, Agents) and now.now:
            said = [t["text"] for t in now.now["talk"] if t["kind"] not in ("say", "question")]
            text, what = commands.said_inside(said[-1]) if said else "", "The last answer"
        else:
            parts = [x for name in ("#text", "#verdict", "#facts") for x in now.query(name)]
            text, what = "\n".join(x.visual.plain for x in parts if x.visual), "This page"
        if text.strip():
            self.copy(text.strip() + "\n")
        self.say(f"{what} is copied." if text.strip() else "There is no text to copy here.")

    def ask_whom_to_stop(self, screen: Agents) -> None:
        run = screen.run_id
        at_work = [a["name"] for a in screen.now["agents"]
                   if a["state"] in ("working", "waiting for you", "not started")]  # fmt: skip

        def stop(got: str | None) -> None:
            if got == talk.EVERYONE:
                screen.halt()
                screen.look()
            elif got:
                talk.stop(self.ws, got, run)
                self.say(f"{got} stops after the step it is on.")

        self.push_screen(Ask("Stop which agent?", [
            (talk.EVERYONE, "All of them"), *((n, n) for n in at_work)],
            "ctrl+c again stops all of them.", again=talk.EVERYONE,
            still=lambda: screen.working), stop)  # fmt: skip

    @work(exclusive=True)
    async def quit(self) -> None:
        """Stop what was started here, and wait until it is gone."""
        going = self.running
        for run in talk.going_on(self.ws):
            if run["pid"] in [p.pid for p in going]:
                talk.halted(self.ws, run["run"])
        for proc in going:
            interrupt(proc.pid)
        for proc in going:
            try:
                await asyncio.wait_for(proc.wait(), 3)
            except TimeoutError:
                os.killpg(proc.pid, signal.SIGKILL)  # it leads its own process group
                await proc.wait()
        self.exit(0)
