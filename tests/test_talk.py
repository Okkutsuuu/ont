"""Texting the agents while they work. No real agents: tests/fake_claude.py stands in for them."""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agent import agents, talk, tools
from agent.__main__ import who_works
from agent.server import build
from agent.workspace import Workspace, WorkspaceError

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRM_ENGINE_HOME", str(tmp_path))
    return Workspace()


@pytest.fixture
def run(ws):
    """A team of two in progress; the tests play the agents."""
    with talk.open_run(ws, "team", dataset="demo", rounds=1, budget=1.0):
        talk.note(ws, "agents", names=["prices", "filings"])
        yield talk.newest(ws)


def line(ws, run, name, **kw):
    return talk.Line(talk._file(ws, run), name, **kw)


def states(ws, run):
    return {a["name"]: a["state"] for a in talk.follow(ws, run)["agents"]}


def test_a_message_rides_on_the_next_answer_of_any_tool_and_only_once(ws, run):
    with line(ws, run, "prices") as prices, line(ws, run, "filings") as filings:
        look = prices.carry(tools.TOOLS["list_ideas"])
        assert "message_from_person" not in look()
        talk.tell(ws, "how is it going?")
        talk.tell(ws, "skip the banks", "prices")
        assert look()["message_from_person"] == ["how is it going?", "skip the banks"]
        assert "message_from_person" not in look()
        assert filings.read_messages() == dict(message_from_person=["how is it going?"])


def test_the_person_sees_who_read_it_and_the_answers(ws, run):
    with line(ws, run, "prices") as prices:
        talk.tell(ws, "hello")
        said = talk.follow(ws, run)["talk"][0]["agents"]
        assert said["prices"]["state"] == "waiting" and said["prices"]["started"]
        assert said["filings"]["state"] == "waiting" and not said["filings"]["started"]
        prices.read_messages()
        assert talk.follow(ws, run)["talk"][0]["agents"]["prices"]["state"] == "read"
        assert prices.answer_person("Two ideas so far.") == dict(sent=True)
        now = talk.follow(ws, run)
        assert now["talk"][0]["agents"]["prices"]["state"] == "answered"
        assert (now["talk"][1]["agent"], now["talk"][1]["text"]) == ("prices", "Two ideas so far.")
        assert states(ws, run) == dict(prices="working", filings="not started")
    assert states(ws, run)["prices"] == "done"
    talk.tell(ws, "too late", "prices")
    assert talk.follow(ws, run)["talk"][-1]["agents"]["prices"]["state"] == "missed"


def test_an_agent_that_asks_waits_for_the_answer(ws, run):
    naps = []

    def nap(seconds):
        naps.append(seconds)
        if len(naps) == 3:
            assert states(ws, run)["prices"] == "waiting for you"
            talk.tell(ws, "yes", "prices")

    with line(ws, run, "prices", sleep=nap) as prices:
        got = prices.ask_person("One more test?")
        assert got == dict(message_from_person=["yes"]) and len(naps) == 3
        assert states(ws, run)["prices"] == "working"


def test_a_question_without_an_answer_ends_as_a_no(ws, run, monkeypatch):
    with line(ws, run, "prices", sleep=lambda s: None) as prices:
        assert "Call ask_person again" in prices.ask_person("One more test?")["next"]
        assert "Call ask_person again" in prices.ask_person("One more test?")["next"]
        asked = [t for t in talk.follow(ws, run)["talk"] if t["kind"] == "ask"]
        assert len(asked) == 1  # waiting longer does not ask twice
        monkeypatch.setattr(talk, "ASK_MOST_S", -1)
        assert "without it" in prices.ask_person("One more test?")["next"]


def test_a_stopped_agent_gets_nothing_but_the_word_to_stop(ws, run):
    with line(ws, run, "prices") as prices, line(ws, run, "filings") as filings:
        talk.stop(ws, "prices", run)
        assert prices.carry(tools.TOOLS["list_ideas"])() == dict(error=talk.STOP)
        assert "ideas" in filings.carry(tools.TOOLS["list_ideas"])()


def test_wrong_names_empty_words_and_quiet_times_are_explained(ws):
    with pytest.raises(WorkspaceError, match="No agents are working"):
        talk.tell(ws, "hello")
    with talk.open_run(ws, "team", dataset="demo"):
        talk.note(ws, "agents", names=["prices"])
        with pytest.raises(WorkspaceError, match="no agent called bob. Working now: prices"):
            talk.tell(ws, "hello", "bob")
        with pytest.raises(WorkspaceError, match="Write something"):
            talk.tell(ws, "  ")
        with pytest.raises(WorkspaceError):
            talk.follow(ws, "../../etc/passwd")
    assert "FIRM_ENGINE_RUN" not in os.environ and talk.going_on(ws) == []


def test_news_about_the_run_is_part_of_what_was_said(ws, run, capsys):
    talk.say_and_note("  Claude's plan is used up.")
    assert "plan is used up" in capsys.readouterr().out
    assert talk.follow(ws, run)["talk"][-1]["text"] == "Claude's plan is used up."


def test_a_spending_cap_is_only_named_when_it_holds_for_all():
    a = argparse.Namespace(budget=1.0)
    assert who_works([("claude", None)], a) == dict(by=["Claude"], budget=1.0)
    both = who_works([("claude", None), ("codex", None)], a)
    assert both == dict(by=["Claude", "Codex"], budget=None)


def test_a_blind_test_cannot_be_texted(ws, monkeypatch):
    with talk.open_run(ws, "blind", dataset="demo"):
        with pytest.raises(WorkspaceError, match="give the answer away"):
            talk.tell(ws, "it is Apple")
        # and its agents would not get a message in any other way
        assert "FIRM_ENGINE_RUN" not in json.dumps(agents.command("claude", "blind", 1.0))

        async def names():
            from mcp import Client

            async with Client(build("blind")) as c:
                return {t.name for t in (await c.list_tools()).tools}

        assert asyncio.run(names()) == {"blind_questions", "blind_submit"}


def test_only_agents_in_a_run_get_the_tools_to_talk(ws, run):
    async def names(line):
        from mcp import Client

        async with Client(build("proposer", line)) as c:
            return {t.name for t in (await c.list_tools()).tools}

    mine = {"read_messages", "answer_person", "ask_person"}
    assert mine <= asyncio.run(names(line(ws, run, "prices")))
    assert not mine & asyncio.run(names(None))


# --- with the real server and a program that stands in for Claude Code ---------------------------


@pytest.fixture
def claude(ws, monkeypatch):
    """`claude` on the PATH is tests/fake_claude.py, and the workspace has the demo prices."""
    tools.TOOLS["demo_dataset"]()
    folder = ws.home / "bin"
    folder.mkdir()
    (folder / "claude").write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{ROOT}/tests/fake_claude.py" "$@"\n'
    )
    (folder / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}:{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    for name in agents.PAID_PER_USE["claude"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(ws.home))
    (ws.home / "warning.json").write_text(json.dumps(dict(warning=list(_warning()))))
    return ws


def _warning():
    from ontivum.plain import WARNING

    return WARNING


def begin(*args, steps):
    return subprocess.Popen([sys.executable, "-m", "ontivum", *args], cwd=ROOT, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True,
                            env=os.environ | dict(FAKE_CLAUDE_STEPS=str(steps)))  # fmt: skip


def until(true, seconds=40):
    end = time.time() + seconds
    while time.time() < end:
        if got := true():
            return got
        time.sleep(0.05)
    raise AssertionError("it did not happen in time")


def said(ws, run, kind):
    return [(t["agent"], t["text"]) for t in talk.follow(ws, run)["talk"] if t["kind"] == kind]


def test_texting_a_whole_team_while_it_works(claude):
    ws, proc = claude, begin("team", "--rounds", "1", steps=60)
    try:
        run = until(lambda: talk.newest(ws))
        until(lambda: list(states(ws, run).values()).count("working") == 2)
        talk.tell(ws, "how is it going?")
        until(lambda: len(said(ws, run, "answer")) == 2)
        assert set(said(ws, run, "answer")) == {
            ("prices", "Heard: how is it going?"), ("filings", "Heard: how is it going?")
        }  # fmt: skip
        talk.tell(ws, "ask me", "prices")
        until(lambda: states(ws, run)["prices"] == "waiting for you")
        talk.tell(ws, "no", "prices")
        until(lambda: ("prices", "Heard: you said no") in said(ws, run, "answer"))
        for name in ("prices", "filings"):
            talk.stop(ws, name, run)
        until(lambda: states(ws, run)["orchestrator"] == "working")
        # the message to everyone was still waiting for the one that had not started
        until(lambda: ("orchestrator", "Heard: how is it going?") in said(ws, run, "answer"))
        talk.stop(ws, "orchestrator", run)
        out, _ = proc.communicate(timeout=40)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
    assert proc.returncode == 0 and "The person stopped you" in out
    assert talk.follow(ws, run)["over"] and talk.going_on(ws) == []


def test_ctrl_c_stops_the_agents_too(claude):
    ws, proc = claude, begin("ask", "what looks good?", steps=600)
    try:
        run = until(lambda: talk.newest(ws))
        until(lambda: states(ws, run).get("assistant") == "working")
        os.killpg(proc.pid, signal.SIGINT)
        proc.communicate(timeout=20)
        assert proc.returncode == 130 and talk.follow(ws, run)["over"]

        def gone():
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                return True

        until(gone, 10)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_a_conversation_goes_on_from_the_question_before(claude, monkeypatch):
    ws, prompts = claude, claude.home / "prompts"
    monkeypatch.setenv("FAKE_CLAUDE_PROMPTS", str(prompts))
    for words in (["what looks good?"], ["--continue", "why that one?"]):
        out, _ = begin("ask", *words, steps=1).communicate(timeout=60)
        assert "Done. Messages: 0." in out and "Not financial advice" in out
    first, second = (json.loads(x) for x in prompts.read_text().splitlines())
    assert "What was said before" not in first
    assert "They: what looks good?\nYou: Done. Messages: 0." in second
    assert second.index("They: what looks good?") < second.index("why that one?")
    talked = [t["text"] for t in talk.conversation(ws, talk.last_question(ws))["talk"]]
    assert talked == ["what looks good?", "Done. Messages: 0.", "why that one?",
                      "Done. Messages: 0."]  # fmt: skip
