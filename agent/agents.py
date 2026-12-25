"""The AI agents that can do the work: Claude Code, Codex and Grok Build.

    python -m agent agents [--json]

Each one is the program its maker ships, unchanged, with the sign-in its user already has. This file
knows how to start it, what it says about itself, and what "your plan is used up" looks like. It
asks the program and never opens its sign-in: no token, address or account name is read or kept.

An agent gets this project's tools, web search if it proposes ideas, and nothing else: no shell and
no files. Codex and Grok Build are not started at all when the copy on this computer does not know
the switches that take those away.
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from agent import talk
from agent.workspace import Workspace

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_S = 1800
PAUSE_S = 1800  # how long an agent rests when it did not say when its plan starts over
ANSWER_TOKENS = 60_000  # each agent cuts long tool answers at a length of its own
NAMES = {"claude": "Claude", "codex": "Codex", "grok": "Grok"}
SIGN_IN = {"claude": "claude auth login", "codex": "codex login", "grok": "grok login"}
PLANS = {"claude": "Claude", "codex": "ChatGPT", "grok": "Grok"}
GET = {  # as each maker's own page says; Grok's is version 2, the first our tools work with
    "claude": "curl -fsSL https://claude.ai/install.sh | bash",
    "codex": "curl -fsSL https://chatgpt.com/codex/install.sh | sh",
    "grok": "curl -fsSL https://x.ai/cli/unified/install.sh | bash",
}

# set for a run, these make the agent bill an account per use and not the plan
PAID_PER_USE = {
    "claude": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK",
               "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY"),
    "codex": ("CODEX_API_KEY",),
    "grok": ("XAI_API_KEY", "GROK_CODE_XAI_API_KEY"),
}  # fmt: skip
# what our own tools need from the person's settings; Codex passes on only what is named
SETTINGS = ("FIRM_ENGINE_HOME", "TWELVEDATA_API_KEY", "SEC_USER_AGENT", "HTTPS_PROXY",
            "https_proxy", "NO_PROXY", "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR")  # fmt: skip
CODEX_OFF = ("shell_tool", "unified_exec", "view_image", "apps", "plugins", "hooks", "goals",
             "memories", "multi_agent", "multi_agent_v2", "browser_use", "browser_use_external",
             "computer_use", "in_app_browser", "image_generation", "tool_suggest")  # fmt: skip
GROK_FLAGS = ("--tools", "--allow", "--deny", "--permission-mode", "--output-format", "--cwd")
GROK_ENV = {
    "GROK_FOLDER_TRUST": "0",  # its folder is one we wrote, so it need not ask
    "GROK_DISABLE_AUTOUPDATER": "1",
    "GROK_MAX_MCP_OUTPUT_BYTES": str(4 * ANSWER_TOKENS),
    **{f"GROK_{who}_{what}_ENABLED": "false" for who in ("CLAUDE", "CURSOR")
       for what in ("MCPS", "HOOKS", "RULES", "SKILLS", "AGENTS")},
}  # fmt: skip
USED_UP = re.compile(r"\b(hit|reached) (your|the) [^.\n]{0,60}\b(limit|cap)\b|"
                     r"(usage|spend|spending) limit (reached|exceeded)|out of (credits|usage)\b|"
                     r"additional usage is off|usage balance exhausted", re.I)  # fmt: skip
GO_ON = """Another agent began this task and stopped when its plan was used up. What it finished is
saved. Look first at what is already there and do only what is missing.

"""


class AgentError(Exception):
    """An agent cannot be used, in a sentence for the person."""


class NoneReady(AgentError):
    """Nobody that may be used can start. `states`: agent to what `ready` says about it."""

    def __init__(self, states: dict[str, tuple[str, str]]):
        super().__init__("; ".join(why for _, why in states.values()))
        self.states = states


# --- asking an agent about itself ----------------------------------------------------------------


def without_alpaca(env) -> dict:
    """Only the agent that the person talks with may look at the paper account."""
    return {k: v for k, v in env.items() if not k.startswith(("ALPACA_", "APCA_"))}


def ask_program(argv: list[str], say: str = "", until: str = "",
                timeout: float = 15) -> tuple[int, str]:  # fmt: skip
    """Run one of an agent's own commands and return what it prints. Everything it started ends
    with it. With `until`, its input stays open until that text appears."""
    with tempfile.TemporaryFile() as out:

        def printed() -> str:
            out.seek(0)
            return out.read(8_000_000).decode(errors="replace")

        try:
            argv = [shutil.which(argv[0]) or argv[0], *argv[1:]]
            p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT,
                                 start_new_session=True,
                                 env=without_alpaca(os.environ))  # fmt: skip
        except OSError as err:
            return 127, str(err)
        try:
            p.stdin.write(say.encode())
            p.stdin.flush()
            end = time.monotonic() + timeout
            while until and until not in printed() and p.poll() is None and time.monotonic() < end:
                time.sleep(0.1)
            if until:  # it has answered; a moment to finish what it is writing
                end = min(end, time.monotonic() + 2)
            p.stdin.close()
            code = p.wait(max(0.1, end - time.monotonic()))
        except (BrokenPipeError, subprocess.TimeoutExpired):
            code = 124
        finally:
            if hasattr(os, "killpg"):
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            p.kill()
            p.wait()
        return code, printed()


def _json(text: str) -> dict:
    """The JSON object in an answer that may have other lines around it."""
    try:
        got = json.loads(text[text.index("{") : text.rindex("}") + 1])
    except ValueError:
        return {}
    return got if isinstance(got, dict) else {}


def _claude_pays() -> tuple[str, str]:
    folder = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    try:
        mine = json.loads((folder / "settings.json").read_text())
    except (OSError, ValueError):
        mine = {}
    mine = mine if isinstance(mine, dict) else {}
    named = {**os.environ, **(mine["env"] if isinstance(mine.get("env"), dict) else {})}
    found = [k for k in PAID_PER_USE["claude"] if named.get(k)] + ["apiKeyHelper"] * bool(
        mine.get("apiKeyHelper")
    )
    if found:
        return "per use", (
            f"{found[0]} is set, so Claude would bill these runs per use and not use your "
            f"Claude plan. In this window, run: unset {found[0]}   If the message stays, "
            f"remove it from {folder / 'settings.json'}.")  # fmt: skip
    status = _json(ask_program(["claude", "auth", "status"])[1])
    if not isinstance(status.get("loggedIn"), bool):
        return "unknown", "could not check which account pays; update Claude Code."
    if not status["loggedIn"]:
        return "signed out", ""
    if status.get("authMethod") not in ("claude.ai", "oauth_token") or status.get("apiKeySource"):
        return "per use", ("Claude Code is signed in with an API key, which is billed per use. Run "
                           "'claude auth login' and choose your Claude plan.")  # fmt: skip
    return "plan", ""


def _codex_pays() -> tuple[str, str]:
    text = ask_program(["codex", "login", "status"])[1].lower()
    if "not logged in" in text:
        return "signed out", ""
    if "logged in" in text and "chatgpt" in text:
        return "plan", ""
    if "logged in" in text and "api key" in text:
        return "per use", ("Codex is signed in with an API key, which is billed per use. Run "
                           "'codex login' and choose your ChatGPT plan.")  # fmt: skip
    return "unknown", "could not check which account pays for Codex; update it."


def _grok_pays() -> tuple[str, str]:
    # its first lines say who is signed in and can name the account: never shown or kept
    head, _, models = ask_program(["grok", "models"])[1].partition("Available models")
    if re.search("not (authenticated|logged in|signed in)", head, re.I):
        return "signed out", ""
    if re.search(r"\bkey\b|API_KEY", head):
        return "per use", ("Grok uses an API key, which is billed per use. Run 'grok login' and "
                           "choose your Grok plan.")  # fmt: skip
    if re.search(r"^\s*[*-] \S+", models, re.M):
        return "plan", ""
    return "unknown", "could not check which account pays for Grok; update it."


def pays(agent: str) -> tuple[str, str]:
    """Who pays for a run: "plan", "per use", "signed out" or "unknown", and what to do about it."""
    if agent == "claude":
        return _claude_pays()
    found = [k for k in PAID_PER_USE[agent] if os.environ.get(k)]
    if found:
        return "per use", (f"{found[0]} is set, so {NAMES[agent]} would bill these runs per use "
                           f"and not use your {PLANS[agent]} plan. In this window, run: "
                           f"unset {found[0]}")  # fmt: skip
    return {"codex": _codex_pays, "grok": _grok_pays}[agent]()


@functools.cache
def _codex_switches(program: str) -> tuple[str, ...]:
    """The parts of this copy of Codex to turn off. It refuses to start on a name it lacks."""
    known = set(re.findall(r"^(\w+)\s", ask_program([program, "features", "list"])[1], re.M))
    return tuple(f for f in CODEX_OFF if f in known)


@functools.cache
def _unfit(agent: str, program: str) -> str | None:
    """Why this copy cannot be kept to our tools, or None."""
    if agent == "codex":
        fine = "shell_tool" in _codex_switches(program)
    elif agent == "grok":
        text = ask_program([program, "--help"])[1]
        if "grok build" not in text.lower():
            return "the 'grok' on this computer is another program, not xAI's Grok Build"
        version = re.search(r"\b(\d+)\.\d+\.\d", ask_program([program, "--version"])[1])
        if not version or int(version[1]) < 2:
            return ("this copy of Grok is too old: its AI cannot see our charts and pictures. Run "
                    "'grok update --channel unified' for version 2")  # fmt: skip
        fine = all(re.search(rf"{flag}\b", text) for flag in GROK_FLAGS)
    else:
        return None
    return None if fine else (f"this copy of {NAMES[agent]} cannot be started without access to "
                              "your files; update it")  # fmt: skip


def ready(agent: str) -> tuple[str, str]:
    """Whether a run can start: "plan" when it can and the person's plan pays. Otherwise "per use",
    "unknown", "signed out", "missing" or "unfit", with a sentence for the person."""
    program = shutil.which(agent)
    if not program:
        return "missing", f"the '{agent}' command is not installed on this computer"
    unfit = _unfit(agent, program)
    if unfit:
        return "unfit", unfit
    state, why = pays(agent)
    if state == "signed out":
        why = (f"{NAMES[agent]} is not signed in: run '{SIGN_IN[agent]}' and choose your "
               f"{PLANS[agent]} plan")  # fmt: skip
    return state, why


# --- how much of the plan is left ----------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    """One limit of a plan: how long it runs, how much is used, and when it starts over."""

    minutes: int
    used: float
    back: float | None

    def shown(self) -> dict:
        left = 0 if self.used >= 100 else max(1, min(100, round(100 - self.used)))
        spans = {300: "5 hours", 1440: "day", 10080: "week", 43200: "month"}
        about = f"{round(self.minutes / 60)} hours" if self.minutes < 2880 else \
            f"{round(self.minutes / 1440)} days"  # fmt: skip
        back = datetime.fromtimestamp(self.back, UTC).isoformat() if self.back else None
        return dict(name=spans.get(self.minutes, about), left_percent=left, starts_over_at=back)


def _window(minutes, used, back) -> list[Window]:
    ok = all(isinstance(x, int | float) and math.isfinite(x) for x in (minutes, used))
    if not ok or not 1 <= minutes <= 527_040:
        return []
    good = isinstance(back, int | float) and 0 < back < 1e11
    return [Window(int(minutes), min(100.0, max(0.0, used)), back if good else None)]


def _codex_limits() -> list[Window] | None:
    """Asked over the interface Codex has for editors. It starts no conversation."""
    asks = [dict(id="hello", method="initialize", params=dict(clientInfo=dict(
        name="ont", title="Ontivum", version="1"))), dict(method="initialized"),
        dict(id="firm-usage", method="account/rateLimits/read")]  # fmt: skip
    lines = "".join(json.dumps(x) + "\n" for x in asks)
    _, text = ask_program(["codex", "app-server"], lines, '"firm-usage"', 20)
    for line in text.splitlines():
        got = _json(line)
        if got.get("id") == "firm-usage":
            limits = (got.get("result") or {}).get("rateLimits")
            if not isinstance(limits, dict):
                return None
            parts = [limits.get(k) or {} for k in ("primary", "secondary")]
            return [w for p in parts for w in _window(p.get("windowDurationMins"),
                    p.get("usedPercent"), p.get("resetsAt"))]  # fmt: skip
    return None


def _grok_limits() -> list[Window] | None:
    got = _json(ask_program(["grok", "usage", "--json"], timeout=20)[1])
    if got.get("status") != "ok":
        return None
    minutes = dict(daily=1440, weekly=10080, monthly=43200).get(str(got.get("period")).lower())
    try:
        back = datetime.fromisoformat(str(got.get("resetsAt"))).timestamp()
    except ValueError:
        back = None
    return _window(minutes, got.get("usedPercent"), back)


def _claude_windows(info: dict) -> list[Window]:
    out = []
    for name, w in (info.get("unifiedWindows") or {}).items():
        minutes = 300 if name == "five_hour" else 10080 if name == "seven_day" else None
        used = w.get("utilization")
        if minutes and isinstance(used, int | float):
            out += _window(minutes, 100 * used, w.get("resetsAt"))
    return out


def _saved() -> Path:
    return Workspace().home / "agents" / "claude-plan.json"


def _keep(windows: list[Window]) -> None:
    """Claude Code tells its limits only with an answer, so the last ones are kept."""
    file = _saved()
    file.parent.mkdir(exist_ok=True)
    part = file.with_name(f"{file.name}.{os.getpid()}-{threading.get_ident()}")
    part.write_text(json.dumps(dict(at=time.time(), windows=[vars(w) for w in windows])))
    part.replace(file)


def _claude_limits() -> tuple[list[Window] | None, float | None]:
    try:
        got = json.loads(_saved().read_text())
        now = time.time()
        fresh = [Window(**w) for w in got["windows"] if w["back"] and w["back"] > now]
        return fresh or None, got["at"]
    except (OSError, ValueError, KeyError, TypeError):
        return None, None


def limits(agent: str) -> tuple[list[Window] | None, float | None]:
    """The plan's limits (None: not known) and when they were read, as a time stamp."""
    if agent == "claude":
        return _claude_limits()
    return {"codex": _codex_limits, "grok": _grok_limits}[agent](), time.time()


def look(agent: str) -> dict:
    """What one agent on this computer says about itself."""
    out = dict(agent=agent, name=NAMES[agent], installed=False, version=None, signed_in=None,
               pays=None, ready=False, problem=None, sign_in_with=SIGN_IN[agent], limits=None,
               limits_read_at=None, limits_note=None)  # fmt: skip
    state, why = ready(agent)
    if state == "missing":
        return out | dict(problem="not installed")
    version = re.search(r"\d+\.\d+[\w.-]*", ask_program([agent, "--version"])[1])
    signed_in = {"plan": True, "per use": True, "signed out": False}.get(state)
    out |= dict(installed=True, version=version[0] if version else None, signed_in=signed_in,
                pays=state if state in ("plan", "per use") else None, ready=state == "plan",
                problem="not signed in" if state == "signed out" else why or None)  # fmt: skip
    if state == "plan":
        windows, at = limits(agent)
        if windows is None:
            out["limits_note"] = "known after its next run" if agent == "claude" else "did not say"
        else:
            out |= dict(limits=[w.shown() for w in windows],
                        limits_read_at=datetime.fromtimestamp(at, UTC).isoformat())  # fmt: skip
            full = [w for w in windows if w.used >= 100]
            if full:
                back = max((w.back for w in full if w.back), default=None)
                out |= dict(ready=False, problem="its plan is used up"
                            + (f"; it starts over {clock(back)}" if back else ""))  # fmt: skip
    return out


def status() -> list[dict]:
    """Every agent, asked side by side. Takes a few seconds and uses nothing of any plan."""
    with ThreadPoolExecutor(max_workers=len(NAMES)) as pool:
        return list(pool.map(look, NAMES))


def table(rows: list[dict]) -> str:
    out = []
    for r in rows:
        head = f"{r['name']:7} {r['version'] or '':10} "
        if r["problem"]:
            fix = f" (run: {r['sign_in_with']})" if r["signed_in"] is False else ""
            out.append(f"{head}{r['problem']}{fix}")
            continue
        parts = [f"{w['left_percent']}% left of the {w['name']}" + (
            f", starts over {clock(datetime.fromisoformat(w['starts_over_at']).timestamp())}"
            if w["starts_over_at"] else "") for w in r["limits"] or []]  # fmt: skip
        said = "; ".join(parts) or (f"plan left: {r['limits_note']}" if r["limits_note"] else
                                    "its plan names no limits")  # fmt: skip
        read_at = datetime.fromisoformat(r["limits_read_at"]).timestamp() if parts else time.time()
        old = f" (as of {clock(read_at)[3:]})" if time.time() - read_at > 600 else ""
        out.append(f"{head}ready, on your {PLANS[r['agent']]} plan. {said}{old}")
    return "\n".join(out)


def clock(at: float) -> str:
    d = datetime.fromtimestamp(at)
    near = abs(at - time.time()) < 20 * 3600
    return f"at {d:%H:%M}" if near else f"on {d:%a %d %b at %H:%M}"


# --- starting an agent ---------------------------------------------------------------------------


def command(agent: str, role: str, budget: float, model: str | None = None,
            who: str = "", effort: str | None = None) -> list[str]:  # fmt: skip
    """The command line of one run. The task itself goes in on its input, never on this line.

    `who` is the agent's name on the team; the tool server gets it as FIRM_ENGINE_AGENT. A blind
    run never does, because a name like "satellite" could give something away."""
    env = {"PYTHONPATH": str(ROOT)}
    if who and role != "blind":
        env |= {"FIRM_ENGINE_AGENT": who} | talk.server_env(who)
    # -P: our own code, also when it is started in a folder that has an `agent` of its own
    args = ["-P", "-m", "agent", "serve", "--role", role]
    web = role == "proposer"  # the only thing besides our tools, for proposers
    line = dict(claude=_claude, codex=_codex, grok=_grok)[agent](env, args, web, budget, model)
    if effort:  # straight after the program and its own command
        at = 2 if agent == "codex" else 1
        line[at:at] = _effort(agent, effort)
    return line


@functools.cache
def _codex_has_effort(program: str) -> bool:
    return "--effort" in ask_program([program, "exec", "--help"])[1]


def _effort(agent: str, level: str) -> list[str]:
    if agent == "codex" and not _codex_has_effort(shutil.which("codex") or "codex"):
        return ["-c", f"model_reasoning_effort={_toml(level)}"]  # copies before 0.180
    return ["--reasoning-effort" if agent == "grok" else "--effort", level]


def _claude(env: dict, args: list[str], web: bool, budget: float, model: str | None) -> list[str]:
    server = dict(command=sys.executable, args=args, env=env)
    # a personal limit on answer length, or a hook that shortens them, would hide data from agents;
    # and at its plan's limit it must stop, not wait for hours, so that another agent can go on
    whole = dict(env=dict(MAX_MCP_OUTPUT_TOKENS=str(ANSWER_TOKENS), CLAUDE_CODE_RETRY_WATCHDOG="0"),
                 disableAllHooks=True)  # fmt: skip
    ours = ["mcp__ont", *(["WebSearch"] if web else [])]
    return ["claude", "-p", "--settings", json.dumps(whole),
            "--output-format", "stream-json", "--verbose", "--no-session-persistence",
            "--max-budget-usd", f"{budget:.2f}", *(["--model", model] if model else []),
            "--mcp-config", json.dumps({"mcpServers": {"ont": server}}),
            "--strict-mcp-config", "--tools", "WebSearch" if web else "",
            "--allowedTools", ",".join(ours)]  # fmt: skip


def _toml(value) -> str:
    """JSON writes strings, lists of strings, numbers and true/false as TOML does."""
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}={_toml(v)}" for k, v in value.items()) + "}"
    return json.dumps(value, ensure_ascii=False)


def _folder(agent: str) -> Path:
    """An empty working folder, so that no project's own instructions reach the agent."""
    folder = Workspace().home / "agents" / agent
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _codex(env: dict, args: list[str], web: bool, budget: float, model: str | None) -> list[str]:
    program = shutil.which("codex") or "codex"
    server = dict(command=sys.executable, args=args, env=env,
                  env_vars=[k for k in SETTINGS if os.environ.get(k)], required=True,
                  default_tools_approval_mode="approve", startup_timeout_sec=120,
                  tool_timeout_sec=TIMEOUT_S)  # fmt: skip
    config = dict(approval_policy="never", web_search="live" if web else "disabled",
                  tool_output_token_limit=ANSWER_TOKENS) | {
        "mcp_servers.ont": server,
        **{f"features.{f}": False for f in _codex_switches(program)}}  # fmt: skip
    return ["codex", "exec", "--json", "--color", "never", "--ephemeral", "--skip-git-repo-check",
            "--ignore-user-config", "--ignore-rules", "--sandbox", "read-only",
            "-C", str(_folder("codex")), *(["-m", model] if model else []),
            *(x for k, v in config.items() for x in ("-c", f"{k}={_toml(v)}")), "-"]  # fmt: skip


def _grok(env: dict, args: list[str], web: bool, budget: float, model: str | None) -> list[str]:
    # Grok reads tool servers from a file in its folder; one folder per role and name
    name = re.sub(r"\W", "-", f"{args[-1]}-{env.get('FIRM_ENGINE_AGENT', '')}").strip("-")
    folder = _folder("grok") / name
    (folder / ".grok").mkdir(parents=True, exist_ok=True)
    # Grok 2 hands its tool servers no settings of the person's. It fills in ${NAME} itself, so no
    # key is written to the file
    env = env | {k: f"${{{k}}}" for k in SETTINGS if os.environ.get(k)}
    server = dict(command=sys.executable, args=args, env=env, startup_timeout_sec=120)
    text = "[mcp_servers.ont]\n" + "".join(f"{k} = {_toml(v)}\n" for k, v in server.items())
    file = folder / ".grok" / "config.toml"
    if not file.exists() or file.read_text() != text:
        file.write_text(text)
    # what is not allowed here is refused, whatever the person's own settings allow.
    # An empty --tools would mean all of them, so its harmless to-do list stays
    return ["grok", "-p", "--cwd", str(folder), "--output-format", "json",
            "--permission-mode", "dontAsk",
            *(["-m", model] if model else []), "--no-subagents", "--no-memory", "--no-plan",
            "--rules", "Use only the tools of the server ont. Any other ends your work.",
            "--tools", "todo_write" + (",web_search" if web else ""),
            *([] if web else ["--disable-web-search"]), "--allow", "MCPTool(ont__*)",
            *(x for rule in ("Bash", "Edit", "Read(**)", "Grep(**)", "WebFetch")
              for x in ("--deny", rule))]  # fmt: skip


def run(command: list[str], prompt: str, trades: bool = False) -> tuple[int, str]:
    """Start one agent and return its exit code and everything it printed.

    trades: it is the one the person talks with, so its tools need the paper account."""
    program = shutil.which(command[0])
    if not program:
        return 127, f"the '{command[0]}' command is not installed on this computer"
    env = os.environ | (GROK_ENV if command[0] == "grok" else {})
    if not trades:
        env = without_alpaca(env)
    try:
        done = subprocess.run([program, *command[1:]], input=prompt, capture_output=True, text=True,
                              cwd=ROOT, timeout=TIMEOUT_S, env=env)  # fmt: skip
    except subprocess.TimeoutExpired:
        return 124, f"stopped after {TIMEOUT_S // 60} minutes"
    return done.returncode, done.stdout.strip() or done.stderr.strip()


@dataclass
class Answer:
    text: str
    used_up: bool = False
    cut_short: bool = False  # it says it went well, but it did not finish
    windows: list[Window] = field(default_factory=list)
    read: int | None = None  # tokens, those it read again from its memory included; None: not said
    wrote: int | None = None
    model: str | None = None

    def count(self, m: dict) -> None:
        """What a run used, from the line in which the agent says so."""
        got = m.get("usage")
        if not isinstance(got, dict):
            return
        # Codex counts what it read again inside its input, the others beside it
        parts = [got.get(k) for k in ("input_tokens", "cache_read_input_tokens",
                                      "cache_creation_input_tokens", "output_tokens")]  # fmt: skip
        parts = [int(x) if isinstance(x, int | float) and math.isfinite(x) else 0 for x in parts]
        self.read, self.wrote = (self.read or 0) + sum(parts[:3]), (self.wrote or 0) + parts[3]
        models = m.get("modelUsage")
        if isinstance(models, dict) and models:  # the one that wrote most, if it used several
            self.model = max(models, key=lambda k: (models[k] or {}).get("outputTokens") or 0)


def read(agent: str, code: int, printed: str) -> Answer:
    """The agent's last words, and whether it stopped because its plan is used up."""
    out, failed, said = Answer(""), "", []
    lines = [printed] if agent == "grok" else printed.splitlines()
    for m in map(_json, lines):
        kind = m.get("type")
        if kind == dict(claude="result", codex="turn.completed").get(agent) or agent == "grok":
            out.count(m)
        if agent == "claude" and kind == "rate_limit_event":
            out.windows = _claude_windows(m.get("rate_limit_info") or {}) or out.windows
        elif agent == "claude" and kind == "result":
            said.append(m.get("result") or "; ".join(map(str, m.get("errors") or []))
                        or str(m.get("subtype")))  # fmt: skip
            out.used_up = m.get("api_error") == "usage_limit_reached"
        elif agent == "codex" and kind == "item.completed":
            item = m.get("item") or {}
            said += [item.get("text") or ""] if item.get("type") == "agent_message" else []
        elif agent == "codex" and kind == "turn.failed":
            failed = str((m.get("error") or {}).get("message"))
        elif agent == "grok" and kind:
            said.append(str(m.get("message") if kind == "error" else m.get("text")))
            if m.get("stopReason") == "cancelled":
                out.cut_short = True
                said.append("stopped early: it asked for something it may not use")
    out.text = (failed or (said[-1] if said else printed)).strip()
    # an agent that finished may well write about limits, so its words count only when it failed
    out.used_up = out.used_up or bool(code and USED_UP.search(out.text))
    return out


# --- who does the work ---------------------------------------------------------------------------

Run = Callable[[list[str], str], tuple[int, str]]


class Crew:
    """The agents that may work, in the order they are asked. When the plan of one is used up, the
    next goes on. With `share`, turns are dealt out among them; otherwise the first does it all."""

    def __init__(self, picks: list[tuple[str, str | None]], budget: float, share: bool = False,
                 run: Run = run, say=print, effort: str | None = None):  # fmt: skip
        self.picks, self.budget, self.share, self.run, self.say = picks, budget, share, run, say
        self.effort = effort
        self.resting: dict[str, float] = {}  # agent -> when it can work again
        self.lock = threading.Lock()

    def back(self) -> float | None:
        """When the first agent can work again, or None while one can."""
        now = time.time()
        rest = [self.resting.get(a, 0) for a, _ in self.picks]
        return None if min(rest) <= now else min(rest)

    def _rest(self, agent: str, answer: Answer) -> None:
        windows = answer.windows or limits(agent)[0] or []
        known = [w.back for w in windows if w.used >= 100 and w.back and w.back > time.time()]
        with self.lock:
            if self.resting.get(agent, 0) > time.time():
                return  # another run of the same agent said so already
            self.resting[agent] = max(known, default=time.time() + PAUSE_S)
        when = f" It starts over {clock(max(known))}." if known else ""
        self.say(f"  {NAMES[agent]}'s plan is used up.{when}")

    def work(self, role: str, prompt: str, who: str = "", turn: int = 0) -> tuple[int, str]:
        """One task, done by whoever can. Returns 0 and the agent's words, or a code and why not."""
        first = turn % len(self.picks) if self.share else 0
        began = False
        for agent, model in self.picks[first:] + self.picks[:first]:
            if self.resting.get(agent, 0) > time.time():
                continue
            if began:
                self.say(f"  {NAMES[agent]} goes on for {who or role}.")
            start = time.monotonic()
            line = command(agent, role, self.budget, model, who, self.effort)
            trades = dict(trades=True) if role == "all" else {}
            code, printed = self.run(line, GO_ON * began + prompt, **trades)
            answer = read(agent, code, printed)
            if agent == "claude" and answer.windows:
                _keep(answer.windows)
            talk.note(Workspace(), "used", by=agent, worker=who or role, effort=self.effort,
                      model=answer.model or model, read=answer.read, wrote=answer.wrote,
                      seconds=round(time.monotonic() - start, 1),
                      left=[w.shown() for w in answer.windows])  # fmt: skip
            if not answer.used_up:
                return code or int(answer.cut_short), answer.text
            self._rest(agent, answer)
            began = True
        names = " and ".join(NAMES[a] for a, _ in self.picks)
        return 75, f"the plan of {names} is used up; work can go on {clock(self.back() or 0)}"


def pick(wanted: list[str] | None, model: str | None = None, pay_per_use: bool = False,
         say=print) -> list[tuple[str, str | None]]:  # fmt: skip
    """The agents for a run, as (agent, model). Raises AgentError when none may start.

    `wanted` are names such as "codex" or "claude:opus"; each must be ready. Without it, every agent
    that is ready on a plan is used, Claude first. An API key is never used unless asked for."""
    named = [tuple([*w.split(":", 1), None][:2]) for w in wanted or []]
    for name, _ in named:
        if name not in NAMES:
            raise AgentError(f"unknown agent '{name}'; choose from {', '.join(NAMES)}")
    if len({name for name, _ in named}) < len(named):
        raise AgentError("name each agent once")
    if model and not named:
        named = [("claude", None)]  # a model belongs to one agent
    if model and len(named) > 1:
        raise AgentError("with several agents, write each model after its name, as in claude:opus")
    asked = named or [(name, None) for name in NAMES]
    with ThreadPoolExecutor(max_workers=len(asked)) as pool:
        states = list(pool.map(lambda x: ready(x[0]), asked))
    fine, problems = [], []
    for (agent, own), (state, why) in zip(asked, states, strict=True):
        if state in ("per use", "unknown"):
            if pay_per_use and (named or agent == "claude"):
                state = "plan"
                if agent != "claude":
                    say(f"{NAMES[agent]} has no spending cap of its own, so --budget does not "
                        "limit it.")  # fmt: skip
            else:
                why += " To pay per use on purpose, add --pay-per-use."
                if agent == "claude":  # a leftover key is worth a stop, not a silent detour
                    raise AgentError(why)
        if state == "plan":
            fine.append((agent, model or own))
        else:
            problems.append(why)
    if not fine:
        raise NoneReady({a: s for (a, _), s in zip(asked, states, strict=True)})
    if named and problems:
        raise AgentError("; ".join(problems))
    return fine
