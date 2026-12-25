"""The `ontivum` command: what it prints, the warning before anything else, and the full screen."""

import asyncio
import json
import os
import re
import signal
import subprocess
import sys
from datetime import date

import pytest

from agent import agents, choice, talk
from agent.public_data import DataError
from agent.workspace import Workspace
from engine.research import DISCLAIMER
from ontivum import app, cli, commands, keys, plain, views
from ontivum.app import (
    Agents,
    Deck,
    Form,
    Help,
    Home,
    Ontivum,
    Output,
    Paper,
    Pick,
    Tests,
    Ticket,
    Trade,
    Warn,
)
from ontivum.charts import Growth, Side, Sky
from ontivum.parts import Ask, Box, Foot, Line, wrapped
from ontivum.wordmark import MARK, NAME, NAME_BIG
from paper import trades
from tests.test_agents import SPENT, home, programs  # noqa: F401  (home, programs: fixtures)
from tests.test_paper import alpaca, buy  # noqa: F401  (alpaca is a fixture)
from tests.test_paper import ask as ask_tool
from tests.test_talk import ROOT, claude, until, ws  # noqa: F401  (claude and ws are fixtures)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """One home with the demo in it, for tests that only read."""
    folder = tmp_path_factory.mktemp("home")
    with pytest.MonkeyPatch.context() as m:
        m.setenv("FIRM_ENGINE_HOME", str(folder))
        cli.accept(Workspace())
        assert cli.main(["demo"]) == 0
    return folder


@pytest.fixture
def demo(made, monkeypatch):
    monkeypatch.setenv("FIRM_ENGINE_HOME", str(made))
    return Workspace()


def say(capsys, *words):
    code = cli.main(list(words))
    out = capsys.readouterr()
    return code, out.out, out.err


# --- the warning ---------------------------------------------------------------------------------


def test_nothing_runs_before_the_warning_was_accepted(ws, capsys):  # noqa: F811
    for words in (["home"], ["trades"], ["team"], ["call", "list_ideas"], ["serve"], []):
        code, out, err = say(capsys, *words)
        assert (code, out) == (1, "") and "read the warning first" in err, words
    code, out, _ = say(capsys, "--help")  # reading about it is fine
    assert code == 0 and DISCLAIMER.split(".")[0] in " ".join(out.split())


def test_new_words_are_shown_again(ws, monkeypatch):  # noqa: F811
    assert cli.must_warn(ws)
    cli.accept(ws)
    assert not cli.must_warn(ws)
    monkeypatch.setattr(plain, "WARNING", (*plain.WARNING, "And one more thing."))
    assert cli.must_warn(ws)


def test_the_warning_says_what_it_must():
    words = " ".join(plain.WARNING)
    for must in ("experiment", "not financial advice", "not financial advisors", "simulated",
                 "don't encourage", "at your own risk", "pretend money",
                 "needs your yes", "never places an order with real money"):  # fmt: skip
        assert must in words


# --- the commands --------------------------------------------------------------------------------


def test_every_view_carries_the_notice(demo, capsys):
    for words in (["home"], ["runs"], ["ideas"], ["data"], ["board"], ["trades", "--plain"],
                  ["screen", "breakout"], ["trades", "breakout", "--losses"]):  # fmt: skip
        code, out, _ = say(capsys, *words)
        assert code == 0 and out.rstrip().endswith(plain.NOTICE), words
        if "--plain" not in words:
            data = json.loads(say(capsys, *words, "--json")[1])
            assert data["simulated"] is True and data["disclaimer"] == DISCLAIMER


def test_trades_add_up_and_say_win_or_loss(demo, capsys):
    data = json.loads(say(capsys, "trades", "breakout", "--json")[1])
    every, t = data["trades"], data["totals"]
    assert len(every) == t["trades"] == t["wins"] + t["losses"] > 50
    assert {x["result"] for x in every} == {"win", "loss"}
    assert all((x["return"] > 0) == (x["result"] == "win") for x in every)
    assert all((x["money_usd"] > 0) == (x["return"] > 0) for x in every)
    assert sum(x["money_usd"] for x in every) == pytest.approx(t["profit_usd"], abs=0.01)
    assert [x["sold"] for x in every] == sorted((x["sold"] for x in every), reverse=True)

    out = say(capsys, "trades", "breakout", "--last", "5")[1]
    assert len(re.findall(r"(?:▲ win|▼ loss)", out)) == 5
    assert f"{t['wins']} wins, {t['losses']} losses" in " ".join(out.split())  # of the whole test

    losses = json.loads(say(capsys, "trades", "breakout", "--losses", "--json")[1])
    assert {x["result"] for x in losses["trades"]} == {"loss"} and losses["totals"] == t
    one = every[0]["stock"]
    mine = json.loads(say(capsys, "trades", "breakout", "--stock", one, "--json")[1])["trades"]
    assert {x["stock"] for x in mine} == {one}


def test_testing_an_idea_with_one_value_or_several(demo, capsys):
    code, out, _ = say(capsys, "test", "breakout", "hold_days=20,40", "stop_pct=0.1")
    assert code == 0 and "holds 40 days" in out and plain.NOTICE in out
    code, _, err = say(capsys, "test", "breakout", "hold_days")
    assert code == 2 and "hold_days=40" in err
    code, _, err = say(capsys, "test", "nonsense")
    assert code == 2 and "moving average cross" in err
    code, _, err = say(capsys, "test", "breakout", "hold_dais=30")
    assert code == 2 and "Did you mean hold_days?" in err
    code, _, err = say(capsys, "test", "breakout", "stop_pct=5")
    assert code == 2 and "10% to 50%" in err


@pytest.mark.parametrize("written, meant", [
    ("stop_pct=15%", 0.15), ("stop_pct=15", 0.15), ("stop_pct=0.15", 0.15), ("min_drop=7", 0.07),
    ("hold_days=15", 15), ("min_move=2.5", 2.5),
])  # fmt: skip
def test_a_share_can_be_written_as_percent(written, meant):
    assert cli.setting(written)[1] == [pytest.approx(meant)]


def test_the_answer_comes_before_the_numbers(demo, capsys):
    out = say(capsys, "test", "breakout")[1]
    assert out.startswith("Breakout did badly, and not by bad luck.\n")
    said = " ".join(out.split())
    for part in ("With this idea, $1,000", "Just holding the whole made-up market instead",
                 "The prices are made up, so this says nothing about real stocks",
                 "of the money was in stocks", "How that is judged",
                 "each new one is judged more strictly"):  # fmt: skip
        assert part in said, part


def test_mistakes_get_one_plain_line(demo, capsys):
    for words, part in ((["trades", "nope"], "NOPE"), (["tell", "hi"], "No agents are working"),
                        (["trades", "--dataset", "x"], "tested on x")):  # fmt: skip
        code, out, err = say(capsys, *words)
        assert code == 1 and part in err and "Traceback" not in err and err.count("\n") < 4


def test_a_program_that_reads_it_gets_its_problems_as_data_too(demo, capsys):
    code, out, _ = say(capsys, "trades", "nope", "--json")
    assert code == 1 and "NOPE" in json.loads(out)["problem"]


@pytest.mark.parametrize("words, part", [
    (["tset"], "Did you mean `ont test`?"), (["--verison"], "Did you mean `ont --version`?"),
    (["runs", "--lats", "3"], "`ont runs --help`"),
])  # fmt: skip
def test_a_typing_mistake_names_what_was_meant(demo, capsys, words, part):
    code, out, err = say(capsys, *words)
    assert (code, out) == (2, "") and part in " ".join(err.split())


def test_an_empty_home_says_how_to_start(ws, capsys):  # noqa: F811
    cli.accept(ws)
    assert "`ont demo`" in say(capsys, "home")[1]
    code, _, err = say(capsys, "trades")
    assert code == 1 and "`ont " in err


def test_the_engine_keeps_its_own_options(demo, capsys, monkeypatch):
    got = []
    monkeypatch.setattr(cli, "engine", lambda argv, prog: got.append(argv) or 0)
    cli.main(["team", "--rounds", "2"])
    cli.main(["team", "--dataset", "other"])
    cli.main(["blind", "--dataset=other"])
    cli.main(["call", "list_ideas"])
    assert got == [["team", "--rounds", "2", "--dataset", "demo"], ["team", "--dataset", "other"],
                   ["blind", "--dataset=other"], ["call", "list_ideas"]]  # fmt: skip


def test_every_command_of_the_engine_is_here():
    said = subprocess.run([sys.executable, "-m", "agent", "--help"], capture_output=True, text=True,
                          cwd=ROOT).stdout  # fmt: skip
    engine = set(re.search(r"\{([a-z,]+)\}", said)[1].split(","))
    here = set(re.findall(r"^    (\w+) ", cli.parser().format_help(), re.M))
    assert engine <= here, engine - here


@pytest.mark.parametrize("line, command", [
    ("test breakout hold_days=40", "test"), ("test insider-buying", "test"), ("trades", "trades"),
    ("test insider buying", "test"), ("trades breakout", "trades"), ("runs", "runs"),
    ("team", "team"), ("team --rounds 3", "team"), ("stocks AAPL MSFT", "stocks"),
    ("blind", "blind"), ("tell @prices hi", "tell"), ("paper", "paper"), ("account", "account"),
    ("confirm", "confirm"), ("ont trades", "trades"), ("HISTORY tesla", "history"),
    ("history of tesla", "history"), ("tesla history", "history"),
    ("compare tesla ford", "history"),
    ("show me the demo please", "demo"), ("ok yes, test breakout please", "test"),
    ("can we try it on made up prices?", "demo"),
    ("i want to practise with pretend money", "paper"),
    ("show me tesla", "history"), ("bye", "quit"), ("quitter", "quit"), ("ayuda", "help"),
    ("go back", "back"), ("breakout test", "test"), ("stop all", "stop"), ("please stop", "stop"),
    ("buy 5 AAPL", "buy"), ("buy 5", "buy"), ("buy $100 of", "buy"),
    ("comprar 5 acciones de Apple", "buy"), ("sell 1 NVDA", "sell"),
    ("what looks good right now", None), ("test whether insiders beat the market", None),
    ("trades that lost money, why?", None), ("team up with me on this", None),
    ("stocks that fell a lot", None), ("ideas for a small account?", None),
    ("paper trades are fun", None), ("", None), ("what is momentum?", None),
    ("can you test whether bosses know more?", None), ("buy when it drops 10%", None),
    ("is it smart to buy after a crash?", None), ("start", None), ("show me a good stock", None),
])  # fmt: skip
def test_a_command_is_told_from_a_sentence(line, command):
    assert commands.read(line.split()).name == command


@pytest.mark.parametrize("line, meant", [
    ("tset breakout", "test"), ("histroy tesla", "history"), ("bye 5 aapl", "buy"),
    ("sel aapl", "sell"), ("qiut", "quit"),
])  # fmt: skip
def test_a_typing_mistake_is_asked_about_and_not_guessed(line, meant):
    got = commands.read(line.split())
    assert (got.name, got.hint) == (None, meant)


@pytest.mark.parametrize("line, wanted", [
    ("buy 5 AAPL", dict(stock="AAPL", shares=5, usd_amount=None)),
    ("buy me 2 apple", dict(stock="AAPL", shares=2, usd_amount=None)),
    ("buy AAPL 100", dict(stock="AAPL", shares=100, usd_amount=None)),
    ("buy $300 of coca cola", dict(stock="KO", shares=None, usd_amount=300.0)),
    ("buy 1 TSLA and sell at 20% profit or 10% loss",
     dict(stock="TSLA", shares=1, usd_amount=None, take_profit_pct=20.0, stop_loss_pct=10.0)),
    ("acheter 2 actions de Tesla", dict(stock="TSLA", shares=2, usd_amount=None)),
    ("buy AAPL", dict(stock="AAPL")),  # how many has to be asked
    ("buy 5 AAPL when it drops 10%", None), ("buy AAPL 10% down", None),
    ("buy 5 AAPL if the moon is full", None), ("buy the dip", None),
])  # fmt: skip
def test_a_purchase_is_understood_whole_or_not_at_all(line, wanted):
    assert commands.purchase(line) == wanted


def test_a_new_rule_or_a_sale_of_some_shares():
    assert commands.new_rules("sell AAPL at 20% profit or 10% loss") == (
        "AAPL", dict(take_profit_pct=20.0, stop_loss_pct=10.0))  # fmt: skip
    assert commands.new_rules("sell AAPL") is None
    assert commands.some_of("sell 1 share of NVDA") == "NVDA" and not commands.some_of("sell NVDA")


def test_a_key_is_never_kept():
    assert commands.secret("my key is PKTEST1234567890ABCD")
    assert commands.secret("0123456789abcdef0123456789abcdef")
    assert not commands.secret("is it smart to buy AAPL after 2020-01-01?")


def test_the_menu_finds_a_command_by_any_of_its_words():
    first = lambda text: next(iter(commands.menu(text)), None)  # noqa: E731
    assert len(commands.menu("/")) > 25 and first("/tes").value == "/test"
    assert first("/exi").value == "/exit" and first("/modle").value == "/model"
    assert [x.value for x in commands.menu("/mo")] == ["/model"]  # one row, not four
    assert "/test insider_buying" in [x.value for x in commands.menu("/test ")]
    assert commands.menu("what is this") == [] == commands.menu("/test breakout hold")


def test_every_line_that_help_offers_is_understood():
    for name, lines_ in commands.HOW.items():
        for line, _ in lines_:
            assert commands.read(line.split()).name, (name, line)
    for c in commands.COMMANDS:
        assert commands.read([c.name]).name == c.name and commands.read([c.name], True).name


# --- the full screen -----------------------------------------------------------------------------


def drive(steps, ws, size=(124, 39), run=None):  # noqa: F811
    async def go():
        app = Ontivum(run, ws=ws)
        async with app.run_test(size=size) as p:
            await p.pause()
            await steps(app, p)

    asyncio.run(go())


async def write(p, text):
    names = {" ": "space", "?": "question_mark", "@": "at", "/": "slash", "=": "equals_sign",
             "_": "underscore", ",": "comma", ".": "full_stop", "%": "percent_sign",
             "$": "dollar_sign", "'": "apostrophe", "!": "exclamation_mark"}  # fmt: skip
    await p.press(*(names.get(c, c) for c in text), "enter")
    await p.pause()


def box(app):
    return app.screen.query_one(Box)


def seen(app, part):
    return str(app.screen.query_one(part).render())


async def wait(p, true, seconds=30):
    for _ in range(seconds * 20):
        if got := true():
            return got
        await p.pause(0.05)
    raise AssertionError("it did not happen in time")


def words(widget):
    """What a drawn widget shows, as plain text."""
    return str(widget.render())


def test_only_yes_gets_past_the_warning(ws):  # noqa: F811
    async def no(app, p):
        assert isinstance(app.screen, Warn)
        await write(p, "sure")
        assert isinstance(app.screen, Warn) and "Type the word yes" in seen(app, "#note")
        await p.press("escape")
        assert app.return_value == 1

    async def yes(app, p):
        await write(p, "yes")
        assert isinstance(app.screen, Home)

    async def again(app, p):
        assert isinstance(app.screen, Home)

    drive(no, ws)
    assert not cli.accepted(ws)
    drive(yes, ws)
    drive(again, ws)


@pytest.mark.parametrize("size", [(124, 39), (200, 60), (100, 30), (80, 24), (60, 18)])
def test_every_screen_draws_at_every_size(demo, size):
    async def steps(app, p):
        assert isinstance(app.screen, Home)
        assert "not financial advice" in words(app.screen.query_one("Foot")).lower()
        await write(p, "trades")
        assert isinstance(app.screen, Deck)
        assert app.screen.query_one("DataTable").max_scroll_x == 0 or size[0] < 80
        assert "not financial advice" in words(app.screen.query_one("Foot")).lower()
        await p.press("down", "down", "enter")
        await wait(p, lambda: isinstance(app.screen, Trade) and app.screen.data)
        assert app.screen.row == 2
        shown = str(app.screen.query_one("#facts").render())
        assert app.screen.deck["trades"][2]["stock"] and "Result" in shown
        await p.press("down")
        await p.pause()
        assert app.screen.row == 3
        await p.press("escape", "escape")
        await p.pause()
        assert isinstance(app.screen, Home)

    drive(steps, demo, size)


def test_a_typed_command_prints_what_the_terminal_would(demo):
    async def steps(app, p):
        await write(p, "runs --last 1")
        await wait(p, lambda: isinstance(app.screen, Output) and "\n" in seen(app, "#text"))
        assert "breakout" in seen(app, "#text") or "insider" in seen(app, "#text")
        assert "ot financial advice" in words(app.screen.query_one("Foot"))

    drive(steps, demo)


def test_help_and_the_shortcuts(demo):
    async def steps(app, p):
        await write(p, "help")
        assert isinstance(app.screen, Help) and "pick who answers" in seen(app, "#text")
        await p.press("escape", "question_mark")
        assert isinstance(app.screen, Home) and "every command" in seen(app, "#shortcuts")
        await p.press("escape")
        assert not app.screen.query_one("#shortcuts").display
        await write(p, "help test")
        assert "test breakout hold_days=40" in seen(app, "#then")
        await write(p, "help tset")
        assert "Did you mean test?" in seen(app, "#note")
        await p.press("enter")
        await p.pause()
        assert app.screen.title_ == "help test"

    drive(steps, demo)


def test_the_menu_on_the_screen(demo):
    async def steps(app, p):
        await p.press("slash")
        await p.pause()
        assert box(app).menu.row.value == "/test"
        await p.press("down", "pagedown")
        assert box(app).menu.at > 2 and "closes the list" in words(app.screen.query_one("Foot"))
        await p.press("escape")
        await p.pause()
        assert not box(app).menu.rows and not box(app).line.value
        await p.press(*"/run")
        await p.pause()
        await p.press("enter")
        await p.pause()
        assert isinstance(app.screen, Tests)

    drive(steps, demo)


def test_a_mistake_comes_back_corrected_and_enter_runs_it(demo):
    async def steps(app, p):
        await write(p, "histroy demoa")
        assert "Did you mean history demoa? Enter runs it." in seen(app, "#note")
        assert box(app).line.value == "history demoa"
        await p.press("enter")
        await wait(p, lambda: isinstance(app.screen, Output) and "DEMOA from" in seen(app, "#text"))
        assert "made up" in seen(app, "#text")
        await write(p, "/zzz")
        assert "No command begins like that" in seen(app, "#note")
        await p.press("ctrl+u")
        await write(p, "/tradse")  # the list under the box shows /trades, and enter takes it
        assert isinstance(app.screen, Deck)
        assert app.chat is None  # nothing of it went to an agent

    drive(steps, demo)


def test_what_was_typed_comes_back(demo):
    async def steps(app, p):
        await write(p, "runs")
        await p.press("escape", *"half a line", "escape")
        await p.pause()
        assert not box(app).line.value and "brings it back" in seen(app, "#note")
        await p.press("up")
        assert box(app).line.value == "half a line"
        await p.press("up")
        assert box(app).line.value == "runs"
        await p.press("ctrl+u", "ctrl+r", *"half")
        await p.pause()
        await p.press("enter")
        assert box(app).line.value == "half a line"
        await p.press("ctrl+u", "ctrl+y")
        assert box(app).line.value == "half a line"
        await write(p, "")
        assert app.history[-1] == "half a line"

    demo_typed = demo.home / "typed.jsonl"
    demo_typed.unlink(missing_ok=True)
    drive(steps, demo)
    demo_typed.unlink(missing_ok=True)


def test_a_key_that_is_typed_into_the_box_goes_nowhere(demo):
    async def steps(app, p):
        await write(p, "PKTEST1234567890ABCD")
        assert "looks like a key" in seen(app, "#note") and isinstance(app.screen, Home)
        assert app.chat is None

    drive(steps, demo)
    typed = demo.home / "typed.jsonl"
    assert not typed.exists() or "PKTEST" not in typed.read_text()


def test_the_list_of_tests_sorts_and_opens(demo):
    async def steps(app, p):
        await write(p, "tests")
        s = app.screen
        assert isinstance(s, Tests) and len(s.tests) >= 2
        await p.press("tab")
        made = [t["totals"]["profit_usd"] for t in s.tests]
        assert made == sorted(made, reverse=True) and "most made first" in s.query_one("Head").about
        await p.press("down", "enter")
        await p.pause()
        assert isinstance(app.screen, Deck) and app.screen.run_id == s.tests[1]["run"]
        assert f"of {len(s.tests)}" in app.screen.query_one("Head").more

    drive(steps, demo)


def test_leaving_a_trade_keeps_the_place_in_the_list(demo):
    async def steps(app, p):
        await write(p, "trades")
        await p.press("enter")
        await wait(p, lambda: isinstance(app.screen, Trade))
        await p.press("down", "down", "escape")
        await p.pause()
        assert app.screen.query_one("DataTable").cursor_row == 2

    drive(steps, demo)


def test_the_next_step_after_a_command_can_be_picked(demo):
    async def steps(app, p):
        await write(p, "test breakout")
        await wait(p, lambda: isinstance(app.screen, Output) and "What next?" in seen(app, "#then"))
        first = app.screen
        await p.press("tab", "tab", "enter")  # the second one: what matches right now
        await wait(p, lambda: app.screen is not first and app.screen.args[:1] == ["screen"])
        await p.press("escape")
        await p.pause()
        assert app.screen is first  # and esc leads back to the answer

    drive(steps, demo)


def test_a_question_with_answers():
    ask = Ask("Which?", [("a", "Make some up", "to see"), ("b", "Download real ones"), ("c", "No")])
    ask.typed = "real"
    assert [x[0] for x in ask.answers] == ["b"]
    ask.typed = "n"  # the start of a word, never the middle of one
    assert [x[0] for x in ask.answers] == ["c"]


def test_a_command_typed_over_a_question_runs(demo):
    async def steps(app, p):
        await write(p, "test nonsense")
        assert isinstance(app.screen, Ask)
        await write(p, "runs")
        await wait(p, lambda: isinstance(app.screen, Tests))

    drive(steps, demo)


def test_prices_that_are_there_already_are_not_downloaded_again(demo, monkeypatch):
    real = dict(dataset="my-stocks", synthetic=False, symbols=["AAPL", "MSFT"],
                last_bar=str(date.today()))  # fmt: skip
    monkeypatch.setattr(Workspace, "datasets", lambda self: [real])
    ask = lambda *names: cli.these_already(["stocks", "my-stocks-2", *names], demo)  # noqa: E731
    assert "You have these already" in ask("MSFT", "AAPL") and not ask("AAPL", "KO")
    real["last_bar"] = "2020-01-02"  # old ones are
    assert not ask("MSFT", "AAPL")


def test_a_key_is_tried_and_then_what_needed_it_goes_on(demo, monkeypatch):
    tried = []

    def save(key):
        tried.append(key)
        if key == "bad":
            raise DataError("Twelve Data does not know this key")
        return "It works."

    monkeypatch.delenv(keys.NAME, raising=False)
    monkeypatch.setattr(keys, "save", save)

    async def steps(app, p):
        await write(p, "key")
        assert isinstance(app.screen, Form)
        await p.press(*"bad", "enter")
        await wait(p, lambda: "does not know this key" in seen(app, "#next"))
        await p.press(*"good", "enter")
        await wait(p, lambda: "Press enter to go on" in seen(app, "#next"))
        await p.press("enter")
        await p.pause()
        assert isinstance(app.screen, Home) and tried == ["bad", "good"]
        await write(p, "key")
        await p.press(*"go", "space", *"back", "enter")  # words, not a key
        await p.pause()
        assert isinstance(app.screen, Home) and len(tried) == 2

    drive(steps, demo)


def test_talking_to_the_assistant(claude, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FAKE_CLAUDE_STEPS", "30")
    cli.accept(claude)

    async def steps(app, p):
        await write(p, "what looks good?")
        chat = await wait(p, lambda: isinstance(app.screen, Agents) and app.screen)
        said = lambda: str(chat.query_one("#said").render())  # noqa: E731
        assert "what looks good?" in said()
        await wait(p, lambda: chat.now and chat.now["agents"][0]["state"] == "working")
        assert "esc stops it" in said()
        await write(p, "look at insiders too")  # while it works
        await wait(p, lambda: "Heard: look at insiders too" in said())
        await wait(p, lambda: "Done. Messages: 1." in said() and not app.running)
        await write(p, "and why?")  # a new question in the same conversation
        await wait(p, lambda: said().count("Done. Messages:") == 2)
        assert "what looks good?" in said() and "and why?" in said()

    drive(steps, claude)


def test_the_team_on_the_screen_and_stopping_one_or_all(claude, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FAKE_CLAUDE_STEPS", "400")
    cli.accept(claude)

    async def steps(app, p):
        await write(p, "team")
        s = await wait(p, lambda: isinstance(app.screen, Agents) and app.screen)
        state = lambda n: next(a["state"] for a in s.now["agents"] if a["name"] == n)  # noqa: E731
        await wait(p, lambda: s.now and len(s.now["agents"]) == 3)
        await wait(p, lambda: state("prices") == state("filings") == "working")
        await p.press("tab")
        assert s.to == "prices"
        await write(p, "only you")
        await wait(p, lambda: "Heard: only you" in str(s.query_one("#said").render()))
        await write(p, "@filings and you")
        await wait(p, lambda: "Heard: and you" in str(s.query_one("#said").render()))
        await p.press("ctrl+c")
        await p.pause()
        await p.press("down", "enter")  # the first agent after "all of them"
        await wait(p, lambda: state("prices") == "stopped")
        assert state("filings") == "working"
        await p.press("ctrl+c")
        await p.pause()
        await p.press("ctrl+c")  # once more: all of them
        await wait(p, lambda: s.now["over"] and not app.running)
        assert "You stopped the team" in str(s.query_one("#said").render())

    drive(steps, claude)


def test_the_question_which_agent_goes_away_when_they_are_done(claude, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FAKE_CLAUDE_STEPS", "30")
    cli.accept(claude)

    async def steps(app, p):
        await write(p, "team")
        s = await wait(p, lambda: isinstance(app.screen, Agents) and app.screen)
        await wait(p, lambda: s.now and s.now["agents"] and s.now["agents"][0]["began"])
        await p.press("ctrl+c")
        await wait(p, lambda: isinstance(app.screen, Ask))
        await wait(p, lambda: app.screen is s and not s.working, 60)  # it used to break here

    drive(steps, claude)


def test_esc_stops_an_answer_and_keeps_what_was_begun(claude, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FAKE_CLAUDE_STEPS", "400")
    cli.accept(claude)

    async def steps(app, p):
        await write(p, "what looks good?")
        chat = await wait(p, lambda: isinstance(app.screen, Agents) and app.screen)
        await wait(p, lambda: chat.now and chat.now["agents"][0]["state"] == "working")
        await p.press(*"draft", "escape")
        await wait(p, lambda: not chat.working and not app.running)
        said = str(chat.query_one("#said").render())
        assert app.screen is chat and said.count("You stopped it") == 1
        assert box(app).line.value == "draft"
        await p.press("escape", "escape")
        await p.pause()
        assert isinstance(app.screen, Home) and "Still talking about" in seen(app, "#state")

    drive(steps, claude)


def test_a_conversation_goes_on_after_leaving(claude, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FAKE_CLAUDE_STEPS", "2")
    cli.accept(claude)

    async def first(app, p):
        await write(p, "what looks good?")
        chat = await wait(p, lambda: isinstance(app.screen, Agents) and app.screen)
        await wait(p, lambda: "Done. Messages: 0." in str(chat.query_one("#said").render()))
        await wait(p, lambda: not app.running)

    async def later(app, p):
        assert "what looks good?" in seen(app, "#state")  # Last time
        await write(p, "resume")
        assert isinstance(app.screen, Ask)
        await p.press("enter")
        await wait(p, lambda: isinstance(app.screen, Agents))
        await wait(p, lambda: "Done. Messages: 0." in seen(app, "#said"))
        await write(p, "and why?")
        await wait(p, lambda: seen(app, "#said").count("Done. Messages: 0.") == 2)
        await wait(p, lambda: not app.running)

    drive(first, claude)
    drive(later, claude)


def test_quitting_stops_what_was_started(claude, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FAKE_CLAUDE_STEPS", "400")
    cli.accept(claude)
    pids = []

    async def steps(app, p):
        await write(p, "what looks good?")
        await wait(p, lambda: isinstance(app.screen, Agents) and app.screen.now
                   and app.screen.now["agents"][0]["state"] == "working")  # fmt: skip
        pids.append(app.running[0].pid)
        await write(p, "/quit")
        await p.press("enter")  # stop it and quit
        await wait(p, lambda: app.return_value == 0 and not app.running)

    drive(steps, claude)

    def gone():
        try:
            os.killpg(pids[0], 0)
        except ProcessLookupError:
            return True

    try:
        until(gone, 15)
    finally:
        if not gone():
            os.killpg(pids[0], signal.SIGKILL)


def test_words_from_an_agent_are_only_text():
    lines = wrapped("[red]hi[/red] \x1b[31mthere\x07", 80, "")
    assert [x.plain for x in lines] == ["[red]hi[/red] there"]


def test_the_price_chart_covers_the_trade(demo):
    deck = views.deck(demo, views.find_run(demo, "breakout"))
    t = deck["trades"][0]
    p = views.prices_around(demo.load_dataset("demo"), t)
    assert p["days"][p["bought"]] == t["bought"] and p["days"][p["sold"]] == t["sold"]
    assert len(p["days"]) == len(p["close"])


def test_going_back_does_not_stop_the_team(claude, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FAKE_CLAUDE_STEPS", "60")
    cli.accept(claude)

    async def steps(app, p):
        await write(p, "team")
        await wait(p, lambda: isinstance(app.screen, Agents) and app.screen.now
                   and app.screen.now["agents"])  # fmt: skip
        await p.press("escape")
        await p.pause()
        assert isinstance(app.screen, Home) and app.running
        await wait(p, lambda: "Agents are still at work" in seen(app, "#state"))
        await write(p, "watch")
        assert isinstance(app.screen, Agents) and app.screen.now["what"] == "team"
        await p.press("escape")
        await write(p, "stop all")
        await wait(p, lambda: not app.running)
        await p.pause(1.2)
        assert "Agents" not in seen(app, "#state")  # no news about what the person stopped

    drive(steps, claude)


# --- paper trades, with the made-up Alpaca of tests/test_paper.py --------------------------------


@pytest.fixture
def paper(alpaca, monkeypatch):  # noqa: F811
    monkeypatch.setattr(trades, "PaperAccount", lambda: alpaca.account)
    monkeypatch.setattr(app, "PaperAccount", lambda: alpaca.account)
    cli.accept(alpaca.ws)
    return alpaca


def orders(alpaca):  # noqa: F811
    return [url for method, url in alpaca.asked if method != "GET"]


def test_paper_trades_as_lines_and_as_data(paper, capsys):
    assert "`ont account`" in say(capsys, "paper")[1]
    buy(paper, take_profit_pct=20, stop_loss_pct=10)
    code, out, _ = say(capsys, "paper")
    assert code == 0 and "● open" in out and "1 still open" in out and "at $120.00" in out
    paper.price["TST"] = 121.0
    paper.tick()
    out = say(capsys, "paper")[1]
    assert "Sold TST" in out and "▲ win" in out and "1 win, 0 losses" in out
    data = json.loads(say(capsys, "paper", "--json")[1])
    assert data["simulated"] and data["totals"]["wins"] == 1 and data["totals"]["open"] == 0
    assert data["totals"]["profit_usd"] == data["trades"][0]["money_usd"] > 0


def test_an_exit_rule_that_is_not_in_place_is_said_first(paper, capsys):
    buy(paper, take_profit_pct=20)
    paper.down = True
    out = say(capsys, "paper")[1]
    assert out.startswith("Problem: TST: no connection to Alpaca")
    paper.asked.clear()
    assert "Problem" not in say(capsys, "paper", "--offline")[1] and not paper.asked


def test_what_the_assistant_writes_down_waits_for_the_person(paper, capsys, monkeypatch):
    prompts = []

    def work(self, role, prompt, who="", turn=0):
        prompts.append(prompt)
        ask_tool("prepare_paper_buy", "TST", shares=3)
        return 0, "I wrote it down."

    monkeypatch.setattr(cli.agents, "pick", lambda *a: [("claude", None)])
    monkeypatch.setattr(cli.agents.Crew, "work", work)
    code, out, _ = say(capsys, "ask", "buy 3 TST")  # no prices saved, and no terminal
    assert code == 0 and "`ont confirm`" in out and "No prices are saved yet" in prompts[0]
    code, _, err = say(capsys, "confirm")  # a script cannot say yes
    assert code == 2 and "only a person" in err and not orders(paper)
    assert "Nothing was done" in say(capsys, "decline")[1]
    assert cli.NOTHING_WAITS in say(capsys, "decline")[1]


def test_only_a_typed_yes_in_its_own_box_places_a_trade(paper):
    async def steps(app, p):
        ask_tool("prepare_paper_buy", "TST", shares=10, take_profit_pct=20)
        t = await wait(p, lambda: isinstance(app.screen, Ticket) and app.screen)
        shown = lambda q: str(t.query_one(q).render())  # noqa: E731
        await write(p, "yes")  # still typing what they were typing when it came up
        assert not t.answered and not orders(paper)
        await wait(p, lambda: isinstance(app.focused, Line))
        await write(p, "yes please do")
        assert not t.answered and "Only the whole word yes" in shown("#next") and not orders(paper)
        await write(p, "yes")
        await wait(p, lambda: isinstance(app.screen, Home))  # it closes by itself
        assert len(orders(paper)) == 1 and "Bought 10 shares of TST" in seen(app, "#note")
        await write(p, "paper")
        assert isinstance(app.screen, Paper)
        assert "at $120.00" in str(app.screen.query_one("#facts").render())
        paper.price["TST"] = 125.0
        paper.tick()
        app.sync_paper()
        await wait(p, lambda: app.screen.now["totals"]["wins"] == 1)
        assert "Sold TST" in str(app.screen.query_one("#news").render())

    drive(steps, paper.ws)


def test_no_or_later_places_nothing(paper):
    async def steps(app, p):
        ask_tool("prepare_paper_buy", "TST", shares=10)
        await wait(p, lambda: isinstance(app.screen, Ticket) and isinstance(app.focused, Line))
        await p.press("escape")  # later
        await p.pause(1.5)
        assert isinstance(app.screen, Home)  # it does not come up again by itself
        await write(p, "confirm")
        await wait(p, lambda: isinstance(app.screen, Ticket) and isinstance(app.focused, Line))
        await write(p, "no")
        await wait(p, lambda: isinstance(app.screen, Home))
        assert "Nothing was done" in seen(app, "#note")
        await write(p, "confirm")  # too late
        assert isinstance(app.screen, Home) and "No paper trade waits" in seen(app, "#note")

    drive(steps, paper.ws)
    assert not orders(paper) and trades.waiting(paper.ws) == []


def read(app):
    """What the question about a paper trade says, all of it."""
    return " ".join(str(x.render()) for x in app.screen.query("#says Static"))


def test_a_purchase_is_typed_read_and_confirmed(paper):
    async def steps(app, p):
        await wait(p, lambda: app.connected)
        await write(p, "buy 5")
        assert "Of which stock?" in seen(app, "#note") and box(app).line.value.strip() == "buy 5"
        await write(p, " TST and sell at 20% profit" if box(app).line.value == "buy 5" else
                    "TST and sell at 20% profit")  # fmt: skip
        await wait(p, lambda: isinstance(app.screen, Ticket) and isinstance(app.focused, Line))
        assert "buy 5 shares of TST" in read(app) and not orders(paper)
        await write(p, "yes")
        await wait(p, lambda: orders(paper))
        await wait(p, lambda: isinstance(app.screen, Home))
        await write(p, "sell TST at 10% profit or 5% loss")
        await wait(p, lambda: isinstance(app.screen, Ticket) and isinstance(app.focused, Line))
        assert "change the exit rule of TST" in read(app)
        await write(p, "no")
        await wait(p, lambda: isinstance(app.screen, Home))
        await write(p, "sell tst")
        await wait(p, lambda: isinstance(app.screen, Ticket) and isinstance(app.focused, Line))
        assert "sell all 5 shares of TST" in read(app)
        assert "Its exit rule ends with it" in read(app)
        await p.press("escape")
        await wait(p, lambda: isinstance(app.screen, Home))
        assert "paper trade open" in seen(app, "#state") or "waits for your" in seen(app, "#state")

    drive(steps, paper.ws)


def test_a_ticket_fits_a_small_terminal(paper):
    async def steps(app, p):
        ask_tool("prepare_paper_buy", "TST", shares=10, take_profit_pct=20, sell_by="2027-01-29")
        t = await wait(p, lambda: isinstance(app.screen, Ticket) and app.screen)
        await wait(p, lambda: isinstance(app.focused, Line))
        assert app.focused.region.height == 1 and app.focused.region.bottom < app.size.height
        says = t.query_one("#says")
        while says.scroll_y < says.max_scroll_y:
            await p.press("pagedown")
            await p.pause()
        assert t.query_one("#next").region.bottom <= app.focused.region.y

    drive(steps, paper.ws, (80, 24))


def test_the_bars_have_one_mark_for_each_trade():
    side = Side()
    counts = [("AAA", 5, 4), ("B", 0, 1), ("C", 18, 5)]
    side.deck = dict(by_stock=[dict(stock=s, wins=w, losses=n) for s, w, n in counts])
    marks = [[2 * part.count("█") + part.count("▌") + part.count("▐")
              for part in row.plain.split("│")] for row in side.stocks(34, 9)]  # fmt: skip
    assert marks == [[4, 5], [1, 0], [5, 18]]
    assert {row.cell_len for row in side.stocks(34, 9)} == {34}


@pytest.mark.parametrize("size", [(120, 31), (176, 27), (96, 18), (86, 15), (76, 11), (60, 9)])
def test_the_home_screen_shows_the_whole_name_with_room_above_it(size):
    sky = Sky()
    sky.shown = 1.0
    rows = sky.draw(*size).plain.split("\n")
    name = [row[0] for row in (NAME_BIG if size[0] >= 84 else NAME)]
    left = (size[0] - len(name[0])) // 2
    top = next(i for i, row in enumerate(rows) if name[0] in row)
    for i, row in enumerate(name):
        assert rows[top + i][left : left + len(row)] == row
    assert not rows[top - 1][left : left + len(name[0])].strip(), "the arcs stay clear of the name"


@pytest.mark.parametrize("size", [(44, 11), (26, 12), (26, 5), (26, 2)])
def test_a_narrow_home_screen_shows_the_whole_logo_or_none(size):
    rows = Sky().draw(*size).plain.split("\n")
    assert sum(row[0] in line for row, line in zip(MARK, rows[-8:], strict=False)) in (0, 4)
    assert any("█" in row for row in rows) == (size[1] >= 4)


@pytest.mark.parametrize("name", [MARK, NAME, NAME_BIG])
def test_the_logo_is_made_of_blocks_that_every_terminal_draws(name):
    for row in name:
        assert len({len(part) for part in row}) == 1 and len(row[0]) == len(name[0][0])
        assert set(row[0]) <= set(" ▀▄▌▐█▖▗▘▙▚▛▜▝▞▟")
        assert all((ch == " ") == (front == " ") for ch, front, _ in zip(*row, strict=True))


@pytest.mark.parametrize("width", [40, 50, 62, 76, 120])
@pytest.mark.parametrize("short", [True, False])
def test_the_notice_is_never_cut_off(width, short):
    row = Foot(("enter", "open"), ("esc", "back"), short=short).draw(width, 1).plain
    assert "Not financial advice" in row and "risk." in row and len(row) <= width
    assert width < 60 or "at your own risk." in row
    many = Foot(*[("page down", f"reads on, {n} of 9") for n in range(6)], short=short)
    row = many.draw(width, 1).plain  # a key gives way, the notice does not
    assert "Not financial advice" in row and "risk." in row and len(row) <= width
    assert width < 60 or "at your own risk." in row


# --- installed and started in any folder ---------------------------------------------------------


@pytest.fixture
def other_copy(tmp_path, monkeypatch):
    """A folder with an older copy in it, and the person is in that folder."""
    for name in ("agent", "engine", "ontivum", "paper"):
        (tmp_path / "old" / name).mkdir(parents=True)
        (tmp_path / "old" / name / "__init__.py").write_text("raise ImportError('the old one')")
    monkeypatch.chdir(tmp_path / "old")


def test_it_never_runs_code_from_the_folder_it_is_started_in(demo, other_copy):
    async def go():
        proc = await Ontivum(ws=demo).start(["runs"], asyncio.subprocess.PIPE)
        out, _ = await proc.communicate()
        assert proc.returncode == 0 and "breakout" in out.decode(), out.decode()

    asyncio.run(go())
    for agent in ("claude", "codex", "grok"):  # the tool server that they start
        text = " ".join(map(str, agents.command(agent, "all", 1)))
        if agent == "grok":
            text = next(demo.home.rglob(".grok/config.toml")).read_text()
        assert re.search(r'"-P", *"-m", *"agent", *"serve"', text), agent
    said = subprocess.run([sys.executable, "-P", "-m", "agent", "tools"], capture_output=True,
                          text=True, env=os.environ | {"PYTHONPATH": str(ROOT)})  # fmt: skip
    assert said.returncode == 0 and "test_idea" in said.stdout, said.stderr


def test_a_fault_is_one_plain_sentence_and_the_rest_is_in_a_file(demo, capsys, monkeypatch):
    monkeypatch.setattr(views, "runs", lambda *a: 1 / 0)
    code, out, err = say(capsys, "runs")
    assert (code, out) == (1, "") and "Traceback" not in err and "ZeroDivisionError" in err
    assert "It is not something you did" in err
    assert "views.runs" in (demo.home / "broke.txt").read_text()


def test_a_program_that_breaks_early_does_not_show_its_code(demo, tmp_path):
    async def go():
        app = Ontivum(ws=demo)
        async with app.run_test(size=(124, 40)):
            log = tmp_path / "log"
            log.write_text("Traceback (most recent call last):\n"
                           "  File \x1b[35m\"x.py\"\x1b[0m, line 3\n"
                           "\x1b[1;35mImportError\x1b[0m: \x1b[35mno name\x1b[0m\n")  # fmt: skip
            await app.push_screen(screen := Agents(None))
            screen.log_file = log
            said = screen.printed()
        assert "ImportError: no name" in said and str(log) in said
        assert "Traceback" not in said and "[35m" not in said and "x.py" not in said

    asyncio.run(go())


def test_it_has_a_data_folder_of_its_own(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "FIRM_ENGINE_HOME"} | {"HOME": str(tmp_path)}
    done = subprocess.run([sys.executable, "-P", "-m", "ontivum", "home"], env=env,
                          capture_output=True, text=True, stdin=subprocess.DEVNULL)  # fmt: skip
    assert "read the warning first" in done.stderr
    assert [x.name for x in tmp_path.iterdir()] == [".ontivum"]


def test_updating(ws, tmp_path, capsys, monkeypatch):  # noqa: F811
    assert "git pull" in say(capsys, "update")[2]  # these tests do not run an installed copy
    monkeypatch.setattr(cli, "installed_from", lambda: tmp_path / "gone")
    assert "is gone" in say(capsys, "update")[2]
    (tmp_path / "it" / ".git").mkdir(parents=True)
    monkeypatch.setattr(cli, "installed_from", lambda: tmp_path / "it")
    assert "needs a terminal window" in say(capsys, "update")[2]
    monkeypatch.setenv("ONT_INSIDE", "1")
    assert "Type quit first" in say(capsys, "update")[2]
    monkeypatch.delenv("ONT_INSIDE")
    ran = []
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(os, "execvp", lambda *a: ran.append(a))
    with talk.open_run(ws, "team"):
        assert "Agents are at work" in say(capsys, "update")[2] and not ran
    say(capsys, "update")
    assert ran == [("sh", ["sh", "-c", cli.UPDATE, str(tmp_path / "it")])]
    monkeypatch.setattr(cli, "installed_from", lambda: "https://example.org/main.tar.gz")
    say(capsys, "update")
    assert ran[1:] == [("sh", ["sh", "-c", cli.UPDATE_WEB, cli.INSTALLER])]


def test_it_only_updates_itself_when_the_person_turned_that_on(ws, capsys, monkeypatch):  # noqa: F811
    ran, file = [], ws.home / "update.json"
    monkeypatch.setattr(os, "execvp", lambda *a: ran.append(a))
    monkeypatch.setattr(cli, "installed_from", lambda: "https://example.org/main.tar.gz")
    for text in (None, "{", "[]", '{"auto": null}'):
        if text:
            file.write_text(text)
        cli.update_first(ws)
    assert not ran
    monkeypatch.setattr(cli, "accepted", lambda ws: True)
    assert "--auto off" in say(capsys, "update", "--auto", "on")[1] and not ran
    with talk.open_run(ws, "team"):
        cli.update_first(ws)
    assert not ran
    cli.update_first(ws)
    cli.update_first(ws)  # once a day
    ((_, line),) = ran
    assert cli.UPDATE_WEB in line[2] and line[3] == cli.INSTALLER
    say(capsys, "update", "--auto", "on")
    say(capsys, "update", "--auto", "off")
    cli.update_first(ws)
    assert len(ran) == 1 and not file.exists()


def test_an_update_that_fails_opens_the_copy_that_is_here(ws, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(cli, "installed_from", lambda: tmp_path)  # no clone, so git pull fails
    ont, ran = tmp_path / "my ont", []
    ont.write_text("#!/bin/sh\necho opened\n")
    ont.chmod(0o755)
    monkeypatch.setattr(sys, "argv", [str(ont)])
    monkeypatch.setattr(os, "execvp", lambda *a: ran.append(a[1]))
    (ws.home / "update.json").write_text('{"auto": "on"}')
    cli.update_first(ws)
    got = subprocess.run(ran[0], capture_output=True, text=True)
    assert got.stdout == "opened\n" and "No update today" in got.stderr


def test_the_growth_chart_drops_its_title_when_it_would_run_into_the_names():
    chart = Growth()
    days = [f"{y}-06-01" for y in range(2016, 2027)]
    curve = dict(account_usd=[1000 + i for i in range(11)], benchmark_usd=[1000] * 11, days=days)
    chart.deck = dict(test=dict(start_usd=1000), curve=curve)
    names = "⠒⠒ this idea  ⠒ ⠒ just holding the market"
    for width in range(44, 100):
        top = chart.draw(width, 10).plain.split("\n")[0]
        title = top.replace(names, "").strip()
        assert names in top and title in ("", "$1,000 from 2016 to 2026"), (width, top)
    assert title


# --- who answers, and what it used ---------------------------------------------------------------


@pytest.fixture
def three(programs):  # noqa: F811
    """A home with the stand-ins for all three agents, signed in."""
    cli.accept(Workspace())
    return programs


def test_agents_and_use_in_the_terminal(three, capsys):
    out = say(capsys, "agents")[1]
    assert "Who answers: whichever AI is ready" in out and "70% left of the 5 hours" in out
    assert "gpt-new, gpt-old" in out and "gpt-inside" not in out and "ultra" not in out
    assert "low, high, max (fewer for gpt-old)" in out and "nothing in the last 7 days" in out
    assert "Claude, opus, high effort" in say(capsys, "use", "claude", "opus", "high")[1]
    code, _, err = say(capsys, "use", "claude", "gpt-9")
    assert code == 2 and "choose from fable, opus, sonnet, haiku" in " ".join(err.split())
    got = json.loads(say(capsys, "agents", "--json")[1])
    assert got["chosen"] == dict(agent="claude", model="opus", effort="high")
    assert "whichever AI is ready" in say(capsys, "use", "any")[1]


def test_the_chosen_agent_answers_a_question(three, capsys, monkeypatch):
    said = json.dumps(SPENT[0][1])
    three("claude", f"if '--model' in a:\n    print({said!r}); sys.exit()")
    choice.choose("claude", "opus", "high")
    code, out, _ = say(capsys, "ask", "how are you?")
    assert code == 0 and out.startswith("hi")
    ws = Workspace()  # noqa: F811
    now = talk.conversation(ws, talk.last_question(ws))
    assert (now["by"], now["model"], now["effort"], now["budget"]) == (
        ["Claude"], "opus", "high", 2.0)  # fmt: skip
    assert now["used"][0]["read"] == 1550 and now["used"][0]["after"] == 2

    async def steps(app, p):
        await write(p, "watch")
        chat = await wait(p, lambda: isinstance(app.screen, Agents) and app.screen)
        shown = lambda: str(chat.query_one("#said").render())  # noqa: E731
        await wait(p, lambda: "claude-opus-5-6, high effort" in shown())
        assert shown().index("hi") < shown().index("1,627 tokens")
        assert chat.query_one("Head").about == "Claude, opus, high effort, on your own plan"

    drive(steps, ws)


@pytest.mark.parametrize("size", [(80, 24), (130, 40)])
def test_picking_an_agent_a_model_and_an_effort(three, size):
    async def steps(app, p):
        await write(p, "model")
        s = await wait(p, lambda: isinstance(app.screen, Pick) and app.screen)
        await wait(p, lambda: s.rows)
        facts = lambda: str(s.query_one("#facts").render())  # noqa: E731
        await p.press("down", "down")  # any, Claude, Codex
        await wait(p, lambda: "your ChatGPT plan" in facts())
        assert "70% of the 5 hours" in facts() and "nothing in the last 7 days" in facts()
        assert choice.chosen()["agent"] is None  # looking changes nothing
        await p.press("enter")
        await p.press("down", "enter")  # the first model after its own default
        await wait(p, lambda: s.on_ == "effort")
        await p.press("up", "enter")  # from the default around to the last level
        await wait(p, lambda: choice.chosen()["effort"])
        assert choice.chosen() == dict(agent="codex", model="gpt-new", effort="max")
        assert s.query_one("Head").about == "Codex, gpt-new, max effort"
        await p.press("left", "down", "enter")  # gpt-old has no max
        await wait(p, lambda: choice.chosen()["model"] == "gpt-old")
        assert choice.chosen()["effort"] is None
        await p.press("escape")
        await wait(p, lambda: isinstance(app.screen, Home))
        await write(p, "effort high")
        await wait(p, lambda: choice.chosen()["effort"] == "high")

    drive(steps, Workspace(), size)


def test_an_agent_that_is_not_installed_cannot_be_picked(home, monkeypatch):  # noqa: F811  # noqa: F811
    cli.accept(Workspace())
    monkeypatch.setenv("PATH", "/nowhere")

    async def steps(app, p):
        await write(p, "/agents")
        s = await wait(p, lambda: isinstance(app.screen, Pick) and app.screen)
        await wait(p, lambda: s.rows)
        await p.press("down", "enter")
        assert "not on this computer" in seen(app, "#facts")
        assert "is not here yet. How to get it is above." in seen(app, "#note")
        assert choice.chosen()["agent"] is None

    drive(steps, Workspace())


def test_a_stocks_years_in_the_terminal(paper, capsys, monkeypatch):
    monkeypatch.delenv("TWELVEDATA_API_KEY", raising=False)
    out = say(capsys, "history", "tst")[1]
    assert "TST from Nov 2019 to Dec 2020: ▲ +120.0%, from $10.00 to $22.00." in out
    assert re.search(r"2019 +10\.00 +11\.00 +▲ \+10\.0% +9\.00 +13\.00  from Nov 2019", out)
    assert "Dividends are not included" in out and "Not financial advice" in out
    code, _, err = say(capsys, "history", "TESLA")
    assert code == 1 and "such as TSLA for Tesla" in err


def test_a_key_the_keychain_refused_is_not_called_saved(monkeypatch):
    monkeypatch.setattr(keys.broker, "keep_item", lambda *_: None)
    monkeypatch.setattr(keys.broker, "read_item", lambda *_: None)
    monkeypatch.setattr(keys.broker, "keychain_text", lambda _: None)
    with pytest.raises(DataError, match="did not keep it"):
        keys._keep(("a", "b"), "typed")


def test_an_empty_pythonpath_entry_runs_nothing_from_this_folder(tmp_path):
    (tmp_path / "rich.py").write_text("print('PLANTED')\n")
    (tmp_path / "signal.py").write_text("print('PLANTED')\n")
    got = subprocess.run(
        [sys.executable, "-P", "-c", "import sys; sys.argv = ['ont', '--version']\n"
         "from ontivum.start import main; main()"], cwd=tmp_path, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}"})  # fmt: skip
    assert got.returncode == 0 and "PLANTED" not in got.stdout, got.stdout + got.stderr
