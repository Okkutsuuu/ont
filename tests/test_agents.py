"""Starting Claude Code, Codex and Grok Build. No real agent runs here: small stand-in programs
print what the real ones printed (Claude Code 2.1.358, Codex 0.180.0, Grok Build 2.0.25)."""

import argparse
import json
import os
import re
import sys
import time
import tomllib
from pathlib import Path

import pytest

from agent import agents, choice, talk, team
from agent.__main__ import main as cli
from agent.agents import AgentError, Crew
from agent.workspace import Workspace

SOON = int(time.time()) + 7200


def told(status, used, **more):
    """What Claude Code says about its plan's five hours, with any other window beside it."""
    five = dict(utilization=used, resetsAt=SOON, status=status)
    return dict(type="rate_limit_event", rate_limit_info=dict(
        status=status, unifiedWindows=dict(five_hour=five, **more)))  # fmt: skip


WEEK = dict(utilization=0.4, resetsAt=SOON + 90_000, status="allowed")
CLAUDE_EVENT = told("allowed", 0.62, seven_day=WEEK)
CLAUDE_OUT = [told("rejected", 1),
    dict(type="result", subtype="success", is_error=True, api_error_status=429,
         api_error="usage_limit_reached",
         result="You've hit your 5-hour limit · resets 5:51am (UTC)")]  # fmt: skip
CODEX_LIMIT = ("You’ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), "
               "visit https://chatgpt.com/settings/usage to purchase more credits or try again at "
               "5:51 AM.")  # fmt: skip
CODEX_OUT = [dict(type="turn.started"), dict(type="error", message=CODEX_LIMIT),
             dict(type="turn.failed", error=dict(message=CODEX_LIMIT))]  # fmt: skip
GROK_OUT = dict(type="error", message="You hit your weekly limit.", cwd="/x")


def lines(rows):
    return "\n".join(json.dumps(r) for r in rows)


def forget():
    """What a program said about itself is asked once; the stand-ins change between tests."""
    for asked in (agents._codex_switches, agents._unfit, agents._codex_has_effort, choice._offers):
        asked.cache_clear()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRM_ENGINE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    for keys in agents.PAID_PER_USE.values():
        for k in keys:
            monkeypatch.delenv(k, raising=False)
    forget()
    return tmp_path


PROGRAMS = {
    "claude": """
if a[:2] == ["auth", "status"]: print(json.dumps(dict(loggedIn=True, authMethod="claude.ai")))
if a == ["--version"]: print("2.1.358 (Claude Code)")
if a == ["--help"]: print("  --effort <level>   Effort level for the current session\\n"
                          "                     (low, medium, high, xhigh, max)")
""",
    "codex": """
if a == ["--version"]: print("codex-cli 0.180.0")
if a == ["login", "status"]: print("Logged in using ChatGPT", file=sys.stderr)
if a == ["features", "list"]: print("shell_tool   stable  true\\nhooks  stable  true")
if a == ["exec", "--help"]: print("  --effort <LEVEL>  Reasoning effort")
if a[:2] == ["debug", "models"]:
    level = lambda *names: [dict(effort=n) for n in names]
    print(json.dumps(dict(models=[
        dict(slug="gpt-old", visibility="list", priority=9,
             supported_reasoning_levels=level("low", "high")),
        dict(slug="gpt-new", visibility="list", priority=1,
             supported_reasoning_levels=level("low", "high", "max", "ultra", "persistent")),
        dict(slug="gpt-inside", visibility="hide", priority=2,
             supported_reasoning_levels=level("low"))])))
if a == ["app-server"]:
    for line in sys.stdin:
        m = json.loads(line)
        if m["method"] == "account/rateLimits/read":
            print(json.dumps(dict(id=m["id"], result=dict(rateLimits=dict(
                primary=dict(usedPercent=30, windowDurationMins=300, resetsAt=SOON),
                secondary=dict(usedPercent=99.7, windowDurationMins=10080, resetsAt=SOON))))),
                flush=True)
            time.sleep(60)  # the real one stays until it is stopped
""",
    "grok": """
if a == ["--version"]: print("grok 2.0.25 (d45bc0d81417, public 1.0.116) [unified]")
if a == ["--help"]: print("Grok Build TUI --tools --allow --deny --permission-mode "
                              "--output-format --cwd --reasoning-effort")
if a == ["models"]:
    print("You are logged in with secret@name.\\n\\nAvailable models:\\n  * grok-4.6 (default)")
if a == ["usage", "--json"]: print(json.dumps(dict(status="ok", usedPercent=0.4, period="weekly",
                                                   resetsAt="2099-01-01T00:00:00Z")))
""",
}


@pytest.fixture
def programs(home, monkeypatch):
    """Put stand-ins for the three programs first on the path; returns how to change one."""
    folder = home / "bin"
    folder.mkdir()
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")

    def put(name, first=""):
        """`first` is asked before the usual answers, which it can end with sys.exit()."""
        file, body = folder / name, first + "\n" + PROGRAMS[name]
        file.write_text(f"#!{sys.executable}\nimport json, os, sys, time\nSOON = {SOON}\n"
                        f"a = sys.argv[1:]\n{body}")  # fmt: skip
        file.chmod(0o755)
        forget()

    for name in PROGRAMS:
        put(name)
    return put


# --- what an agent says about itself -------------------------------------------------------------


def test_status_of_three_ready_agents(programs, capsys):
    began = time.monotonic()
    claude, codex, grok = agents.status()
    assert time.monotonic() - began < 15  # Codex is let go once it has answered
    assert all(r["ready"] and r["pays"] == "plan" for r in (claude, codex, grok))
    assert claude["limits"] is None and "next run" in claude["limits_note"]
    assert [(w["name"], w["left_percent"]) for w in codex["limits"]] == [
        ("5 hours", 70),
        ("week", 1),
    ]
    assert [(w["name"], w["left_percent"]) for w in grok["limits"]] == [("week", 100)]
    assert "secret" not in json.dumps(agents.status())
    assert cli(["agents"]) == 0 and "70% left of the 5 hours" in capsys.readouterr().out
    assert cli(["agents", "--json"]) == 0 and len(json.loads(capsys.readouterr().out)) == 3


SIGNED_OUT = "You are not authenticated.\\n\\nAvailable models:\\n  * grok-4.6"
KEY = "You are using XAI_API_KEY.\\n\\nAvailable models:\\n  * grok-4.6"


@pytest.mark.parametrize("name, asked, answer, problem", [
    ("codex", "login", "Not logged in", "not signed in"),
    ("codex", "login", "Logged in using an API key - hidden", "billed per use"),
    ("codex", "login", "something new", "could not check"),
    ("grok", "models", SIGNED_OUT, "not signed in"),
    ("grok", "models", KEY, "billed per use"),
    ("grok", "--help", "grok, a community tool", "another program"),
    ("grok", "--help", "Grok Build --allow --deny", "without access"),
    ("grok", "--version", "grok 1.0.116 (d45bc0d81417)", "grok update --channel unified"),
    ("codex", "features", "new_shell  stable  true", "without access"),
])  # fmt: skip
def test_an_agent_that_should_not_start(programs, name, asked, answer, problem):
    programs(name, f'if a[0] == "{asked}": print("{answer}"); sys.exit()')
    row = agents.look(name)
    assert not row["ready"] and problem in row["problem"]
    assert "hidden" not in json.dumps(row)


@pytest.mark.parametrize("name, key", [("codex", "CODEX_API_KEY"), ("grok", "XAI_API_KEY")])
def test_a_leftover_key_is_found(programs, monkeypatch, name, key):
    monkeypatch.setenv(key, "hidden")
    state, why = agents.ready(name)
    assert state == "per use" and f"unset {key}" in why and "hidden" not in why


def test_a_missing_agent(home, monkeypatch):
    monkeypatch.setenv("PATH", str(home))
    assert [r["problem"] for r in agents.status()] == ["not installed"] * 3
    with pytest.raises(AgentError, match="not installed"):
        agents.pick(None)


def test_a_command_that_hangs_ends_with_all_it_started(programs):
    programs("claude", 'import subprocess\nsubprocess.Popen(["sleep", "300"])\ntime.sleep(300)')
    began = time.monotonic()
    assert agents.ask_program(["claude"], timeout=1)[0] == 124
    assert time.monotonic() - began < 5


# --- starting one --------------------------------------------------------------------------------


def config(line):
    """Codex's settings, read back the way Codex reads them."""
    pairs = [line[i + 1] for i, x in enumerate(line) if x == "-c"]
    out = {}
    for p in pairs:
        key, value = p.split("=", 1)
        out[key] = tomllib.loads(f"x = {value}")["x"]
    return out


def grok_file(line):
    return (Path(line[line.index("--cwd") + 1]) / ".grok" / "config.toml").read_text()


def test_every_agent_gets_our_tools_and_its_name(programs, home):
    claude = agents.command("claude", "proposer", 0.5, "opus", "prices")
    server = json.loads(claude[claude.index("--mcp-config") + 1])["mcpServers"]["ont"]
    codex = config(agents.command("codex", "proposer", 0.5, None, "prices"))
    grok = agents.command("grok", "proposer", 0.5, None, "prices")
    file = tomllib.loads(grok_file(grok))
    for s in (server, codex["mcp_servers.ont"], file["mcp_servers"]["ont"]):
        assert s["env"]["FIRM_ENGINE_AGENT"] == "prices" and s["args"][-1] == "proposer"
    assert claude[claude.index("--max-budget-usd") + 1] == "0.50" and "opus" in claude


def test_no_agent_gets_a_shell_or_files(programs):
    codex = agents.command("codex", "proposer", 1)
    assert (
        config(codex)["features.shell_tool"] is False and config(codex)["features.hooks"] is False
    )
    assert "features.view_image" not in config(codex)  # this copy has no such part, and would stop
    assert codex[codex.index("--sandbox") + 1] == "read-only"
    assert config(codex)["approval_policy"] == "never" and "--ignore-user-config" in codex
    grok = agents.command("grok", "proposer", 1)
    assert set(grok[grok.index("--tools") + 1].split(",")) == {"todo_write", "web_search"}
    denied = {grok[i + 1] for i, x in enumerate(grok) if x == "--deny"}
    assert {"Bash", "Edit", "Read(**)"} <= denied and "--always-approve" not in grok
    assert grok[grok.index("--permission-mode") + 1] == "dontAsk"


@pytest.mark.parametrize("name", list(agents.NAMES))
def test_a_blind_agent_has_no_web_and_no_name(programs, name):
    line = agents.command(name, "blind", 1, None, "satellite")
    text = json.dumps(line)
    if name == "grok":
        text += grok_file(line)
        assert "--disable-web-search" in line
    if name == "codex":
        assert config(line)["web_search"] == "disabled"
    assert "FIRM_ENGINE_AGENT" not in text and "WebSearch" not in text and ",web_search" not in text


def test_keys_are_passed_by_name_only(programs, monkeypatch):
    monkeypatch.setenv("TWELVEDATA_API_KEY", "hidden")
    for name in agents.NAMES:
        assert "hidden" not in json.dumps(agents.command(name, "proposer", 1))
    server = config(agents.command("codex", "proposer", 1))["mcp_servers.ont"]
    assert "TWELVEDATA_API_KEY" in server["env_vars"]
    file = grok_file(agents.command("grok", "proposer", 1))
    assert 'TWELVEDATA_API_KEY="${TWELVEDATA_API_KEY}"' in file and "hidden" not in file


def test_the_task_goes_in_on_the_input(programs):
    say = 'json.dumps(dict(type="result", text=sys.stdin.read() + os.environ["GROK_FOLDER_TRUST"]))'
    programs("grok", f'if a[0] == "-p": print({say}); sys.exit()')
    task = "a 'quoted' $(task) \\"
    code, printed = agents.run(agents.command("grok", "proposer", 1), task)
    assert code == 0 and agents.read("grok", code, printed).text == task + "0"


# --- reading an answer ---------------------------------------------------------------------------


def test_last_words_and_limits():
    done = [CLAUDE_EVENT, dict(type="result", subtype="success", result="Two ideas.")]
    got = agents.read("claude", 0, lines(done))
    assert got.text == "Two ideas." and not got.used_up
    assert [w.used for w in got.windows] == [62, 40]
    words = [dict(type="item.completed", item=dict(type="agent_message", text=t)) for t in "ab"]
    assert agents.read("codex", 0, lines(words)).text == "b"
    assert (
        agents.read("grok", 0, json.dumps(dict(type="result", text="Done."), indent=1)).text
        == "Done."
    )


@pytest.mark.parametrize("name, printed", [
    ("claude", lines(CLAUDE_OUT)), ("codex", lines(CODEX_OUT)), ("grok", json.dumps(GROK_OUT)),
    ("grok", "Error: You’ve reached your free Grok Build usage limit for now."),
    ("grok", "Error: grok-4.7: You're out of usage. Ask your admin to increase your limit."),
])  # fmt: skip
def test_a_used_up_plan_is_recognised(name, printed):
    got = agents.read(name, 1, printed)
    assert got.used_up and "limit" in got.text


@pytest.mark.parametrize("name, code, printed", [
    ("claude", 1, lines([dict(type="result", is_error=True, api_error_status=529,
                              result="API Error: 529 Overloaded.")])),
    ("claude", 1, lines([dict(type="result", subtype="error_max_budget_usd", errors=["Budget"])])),
    ("codex", 1, lines([dict(type="turn.failed", error=dict(message="401 Unauthorized"))])),
    ("codex", 0, lines([dict(type="item.completed", item=dict(
        type="agent_message", text="Oil hit the daily limit, so the usage limit reached news."))])),
    ("grok", 1, json.dumps(dict(type="error", message="Couldn't start session"))),
])  # fmt: skip
def test_other_endings_are_not_a_used_up_plan(name, code, printed):
    got = agents.read(name, code, printed)
    assert not got.used_up and got.text and not got.text.startswith("{")


def test_a_grok_run_that_was_cut_short_did_not_go_well(programs):
    printed = json.dumps(dict(type="result", text="", stopReason="cancelled"))
    code, text = Crew([("grok", None)], 1, run=lambda c, p: (0, printed)).work("proposer", "x")
    assert code == 1 and "stopped early" in text


def test_claudes_limits_are_kept_for_the_next_look(programs):
    printed = lines([CLAUDE_EVENT, dict(type="result", result="ok")])
    Crew([("claude", None)], 1, run=lambda c, p: (0, printed)).work("proposer", "x")
    row = agents.look("claude")
    assert [w["left_percent"] for w in row["limits"]] == [38, 60] and row["ready"]
    Crew([("claude", None)], 1, run=lambda c, p: (1, lines(CLAUDE_OUT)),
         say=lambda s: None).work("proposer", "x")  # fmt: skip
    row = agents.look("claude")
    assert not row["ready"] and "used up" in row["problem"]


# --- who does the work ---------------------------------------------------------------------------


def test_the_next_agent_goes_on_when_a_plan_is_used_up(programs):
    ran, said = [], []
    finished = lines([dict(type="item.completed", item=dict(type="agent_message", text="Done."))])

    def run(line, prompt):
        ran.append((line[0], prompt))
        return (1, lines(CLAUDE_OUT)) if line[0] == "claude" else (0, finished)

    crew = Crew([("claude", None), ("codex", None)], 1, run=run, say=said.append)
    assert crew.work("proposer", "Find ideas.", "prices") == (0, "Done.")
    assert [a for a, _ in ran] == ["claude", "codex"]
    assert ran[0][1] == "Find ideas." and ran[1][1].startswith("Another agent began this task")
    assert "Claude's plan is used up. It starts over at" in said[0] and "Codex goes on" in said[1]
    # Claude is left alone until its plan starts over, and the task is a fresh one for Codex
    assert crew.work("proposer", "More.", "filings")[0] == 0
    assert ran[-1] == ("codex", "More.") and crew.back() is None
    crew.resting["claude"] = time.time() - 1
    crew.work("proposer", "Again.")
    assert ran[-2][0] == "claude"


def test_all_plans_used_up(programs):
    out = dict(claude=lines(CLAUDE_OUT), codex=lines(CODEX_OUT))
    crew = Crew([("claude", None), ("codex", None)], 1, run=lambda c, p: (1, out[c[0]]),
                say=lambda s: None)  # fmt: skip
    code, text = crew.work("proposer", "x")
    assert code == 75 and "Claude and Codex is used up" in text and crew.back()
    assert crew.back() <= SOON


def test_an_error_is_not_handed_over(programs):
    crew = Crew([("claude", None), ("codex", None)], 1, run=lambda c, p: (1, "crashed"))
    assert crew.work("proposer", "x") == (1, "crashed") and not crew.resting


def test_named_agents_share_the_work(programs):
    ran = []
    crew = Crew(
        [("claude", None), ("codex", "m")], 1, True, lambda c, p: (ran.append(c[0]), (0, ""))[1]
    )
    for turn in range(3):
        crew.work("proposer", "x", turn=turn)
    assert ran == ["claude", "codex", "claude"]


def test_picking_agents(programs, monkeypatch):
    assert agents.pick(None) == [("claude", None), ("codex", None), ("grok", None)]
    assert agents.pick(["codex", "claude:opus"]) == [("codex", None), ("claude", "opus")]
    assert agents.pick(None, "opus") == [("claude", "opus")]
    for wrong in (["gemini"], ["codex", "codex"]):
        with pytest.raises(AgentError):
            agents.pick(wrong)
    with pytest.raises(AgentError, match="claude:opus"):
        agents.pick(["claude", "codex"], "opus")


def test_a_key_is_used_only_when_asked_for(programs, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "hidden")
    with pytest.raises(AgentError, match="unset ANTHROPIC_API_KEY.*--pay-per-use"):
        agents.pick(None)  # not passed over in silence although Codex is ready
    assert agents.pick(["codex"]) == [("codex", None)]
    assert agents.pick(None, None, True)[0] == ("claude", None)
    monkeypatch.setenv("CODEX_API_KEY", "hidden")
    with pytest.raises(AgentError, match="CODEX_API_KEY"):
        agents.pick(["codex"])
    said = []
    assert agents.pick(["codex"], None, True, said.append) == [("codex", None)]
    assert "no spending cap" in said[0]
    assert "codex" not in dict(agents.pick(None, None, True))  # it was not named, so it is left out


def test_an_agent_that_is_not_ready_is_left_out_or_named(programs):
    programs("claude", 'if a[0] == "auth": print(json.dumps(dict(loggedIn=False))); sys.exit()')
    assert agents.pick(None)[0] == ("codex", None)
    with pytest.raises(AgentError, match="claude auth login"):
        agents.pick(["claude", "codex"])


def test_team_waits_until_the_plan_starts_over(home, monkeypatch, capsys):
    from agent import tools

    tools.TOOLS["demo_dataset"]()
    crew, naps = Crew([("claude", None)], 1), []
    worked = iter([True, False, True])

    def one_round(*a):
        ok = next(worked)
        crew.resting = {} if ok else {"claude": time.time() + 600}
        return ok

    monkeypatch.setattr(team, "one_round", one_round)
    assert team.team("demo", 2, 2, 0, 1, crew, sleep=naps.append) == 0
    assert [n for n in naps if n] == [pytest.approx(600, abs=5)]
    assert "Going on at" in capsys.readouterr().out


# --- which model and effort, and what a run used --------------------------------------------------


def test_only_what_an_agent_says_it_can_do_is_offered(programs):
    assert choice.offers("claude")["opus"] == ("low", "medium", "high", "xhigh", "max")
    codex = choice.offers("codex")
    assert list(codex) == ["gpt-new", "gpt-old"]  # the hidden one is left out
    assert codex["gpt-new"] == ("low", "high", "max")  # no levels that start more agents
    assert choice.offers("grok") == {"grok-4.6": ("low", "medium", "high", "xhigh")}
    assert choice.efforts("codex", None) == ("low", "high")  # what its default surely takes


def test_a_choice_is_kept_and_words_can_be_left_out(programs):
    def use(line):
        now = choice.read(line.split())
        assert now == choice.chosen()
        return now["agent"], now["model"], now["effort"]

    assert choice.chosen() == dict(agent=None, model=None, effort=None)
    assert use("claude opus high") == ("claude", "opus", "high")
    assert use("sonnet") == ("claude", "sonnet", "high")
    assert use("max") == ("claude", "sonnet", "max")
    assert use("claude-opus-5-6") == ("claude", "claude-opus-5-6", "max")
    assert use("gpt-new max") == ("codex", "gpt-new", "max")  # it knows whose model that is
    assert use("gpt-old") == ("codex", "gpt-old", None)  # which has no max
    assert use("Codex HIGH") == ("codex", None, "high")
    for wrong in ("codex gpt-old max", "codex gpt-6", "grok 1 2 3", "claude --effort"):
        with pytest.raises(AgentError):
            use(wrong)
    assert use("codex") == ("codex", None, None)
    assert use("any") == (None, None, None)
    with pytest.raises(AgentError, match="name the agent first"):
        use("high")
    choice._file().write_text("{broken")
    assert choice.chosen()["agent"] is None


def test_an_agent_that_is_not_there_cannot_be_chosen(home, monkeypatch):
    monkeypatch.setenv("PATH", str(home))
    with pytest.raises(AgentError, match="Grok is not installed"):
        choice.choose("grok")


def test_the_choice_holds_for_a_run_unless_an_option_says_otherwise(programs):
    def settle(budget=None, **given):
        a = argparse.Namespace(**dict(agent=None, model=None, effort=None, pay_per_use=False,
                                      budget=budget) | given)  # fmt: skip
        return *choice.settle(a, 1.0), a.budget

    every = [("claude", None), ("codex", None), ("grok", None)]
    assert settle() == (every, None, 1.0)
    assert settle(effort="high") == (every[:1], "high", 2.0)
    choice.choose("claude", "opus", "max")
    assert settle() == ([("claude", "opus")], "max", 5.0)
    assert settle(budget=0.3) == ([("claude", "opus")], "max", 0.3)
    assert settle(effort="low") == ([("claude", "opus")], "low", 1.0)
    assert settle(agent=["codex"]) == ([("codex", None)], None, 1.0)
    with pytest.raises(AgentError, match="no effort 'max'"):
        settle(agent=["codex:gpt-old"], effort="max")
    with pytest.raises(AgentError, match="one agent"):
        settle(agent=["codex", "claude"], effort="high")


def test_the_effort_is_on_the_command_line(programs):
    line = agents.command("claude", "all", 1, "opus", "", "high")
    assert line[:3] == ["claude", "--effort", "high"]
    assert agents.command("codex", "all", 1, None, "", "high")[:4] == [
        "codex", "exec", "--effort", "high"]  # fmt: skip
    assert agents.command("grok", "all", 1, None, "", "low")[1:3] == ["--reasoning-effort", "low"]
    assert "--effort" not in agents.command("claude", "all", 1)
    programs("codex", 'if a == ["exec", "--help"]: print("Usage"); sys.exit()')  # an older copy
    line = agents.command("codex", "all", 1, None, "", "high")
    assert line[:4] == ["codex", "exec", "-c", 'model_reasoning_effort="high"']


# the lines Claude Code 2.1.358 and Codex 0.180.0 printed, and Grok 2.0.25's manual shows
SPENT = [
    ("claude", dict(type="result", result="hi", usage=dict(
        input_tokens=1200, cache_read_input_tokens=300, cache_creation_input_tokens=50,
        output_tokens=77), modelUsage={"claude-haiku-5-5": dict(outputTokens=3),
                                       "claude-opus-5-6": dict(outputTokens=74)}),
     (1550, 77, "claude-opus-5-6")),
    ("codex", dict(type="turn.completed", usage=dict(
        input_tokens=1200, cached_input_tokens=300, output_tokens=77, reasoning_output_tokens=11)),
     (1200, 77, None)),
    ("grok", dict(type="result", text="hi", usage=dict(
        input_tokens=900, cache_read_input_tokens=100, output_tokens=50),
        modelUsage={"grok-4.6": dict(outputTokens=50)}), (1000, 50, "grok-4.6")),
    ("grok", dict(type="result", text="hi", usage_is_incomplete=True), (None, None, None)),
    ("claude", dict(type="result", result="hi", usage="?", modelUsage=3), (None, None, None)),
]  # fmt: skip


@pytest.mark.parametrize("agent, line, want", SPENT)
def test_what_a_run_used_is_read_from_its_answer(agent, line, want):
    got = agents.read(agent, 0, json.dumps(line))
    assert (got.read, got.wrote, got.model) == want


def test_what_was_used_is_kept_and_added_up(programs):
    ws, printed = Workspace(), [lines([CLAUDE_EVENT, SPENT[0][1]]), json.dumps(SPENT[3][1])]
    crew = Crew([("claude", "opus"), ("grok", None)], 1, True, lambda c, p: (0, printed.pop(0)),
                effort="high")  # fmt: skip
    with talk.open_run(ws, "team", dataset="demo"):
        run = os.environ["FIRM_ENGINE_RUN"]
        crew.work("proposer", "x", "prices", 0)
        crew.work("proposer", "x", "filings", 1)
    used = talk.follow(ws, run)["used"]
    assert [u["worker"] for u in used] == ["prices", "filings"]
    assert re.fullmatch(r"claude-opus-5-6, high effort, \d+ s, 1,627 tokens",
                        choice.receipt(used[0]))  # fmt: skip
    assert re.fullmatch(r"Grok, high effort, \d+ s", choice.receipt(used[1]))
    assert choice.tokens(used[1]) == "Grok did not say what it used"
    spent = choice.spent(ws)
    assert choice.total("claude", spent["claude"]) == (
        "1 run in the last 7 days: read 1,550 tokens, wrote 77")  # fmt: skip
    assert "Grok did not say how many" in choice.total("grok", spent["grok"])
    assert choice.total("codex", spent.get("codex")) == "nothing in the last 7 days"
    assert choice.spent(ws, days=-1) == {}
