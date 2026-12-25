"""Which agent, model and effort the person wants, and what their agents used.

The choice is kept in <home>/agent.json and holds until another is made, for questions, the team
and blind tests. An option on the command line goes before it. Only what the copy on this computer
says it can do is offered: each agent is asked, and no list is kept here except Claude's short
model names, which Claude Code has no command to list.
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import shutil
import time

from agent import agents, talk
from agent.agents import GET, NAMES, AgentError, ask_program
from agent.workspace import Workspace

ANY = "any"
CLAUDE_MODELS = ("fable", "opus", "sonnet", "haiku")  # each means the newest of its family
GROK_EFFORTS = ("low", "medium", "high", "xhigh")  # from Grok Build's manual, /effort
# Codex would hand parts of the work to more agents, or go on without end. Ours work alone.
NOT_HERE = {"ultra", "persistent"}
MORE = dict(high=2, xhigh=3, max=5)  # thinking harder costs more, so the cap goes up with it
DAY = 24 * 3600


# --- what each agent offers ----------------------------------------------------------------------


@functools.cache
def _offers(agent: str, program: str) -> dict[str, tuple[str, ...]]:
    if agent == "claude":
        text = " ".join(ask_program([program, "--help"])[1].split())
        found = re.search(r"--effort <\w+> [^(]*\(([\w, ]+)\)", text)
        efforts = tuple(found[1].split(", ")) if found else ()
        return {m: efforts for m in CLAUDE_MODELS}
    if agent == "codex":
        try:
            got = json.loads(ask_program([program, "debug", "models", "--bundled"])[1])
            shown = sorted((m for m in got["models"] if m["visibility"] == "list"),
                           key=lambda m: m["priority"])  # fmt: skip
            return {m["slug"]: tuple(e["effort"] for e in m["supported_reasoning_levels"]
                                     if e["effort"] not in NOT_HERE) for m in shown}  # fmt: skip
        except (ValueError, KeyError, TypeError):
            return {}
    listed = ask_program([program, "models"])[1].partition("Available models")[2]
    efforts = GROK_EFFORTS if "--reasoning-effort" in ask_program([program, "--help"])[1] else ()
    return {m: efforts for m in re.findall(r"^\s*[*-] (\S+)", listed, re.M)}


def offers(agent: str) -> dict[str, tuple[str, ...]]:
    """The models this copy of an agent names, each with the effort levels it takes."""
    program = shutil.which(agent)
    return _offers(agent, program) if program else {}


def efforts(agent: str, model: str | None) -> tuple[str, ...]:
    """The levels for a model. For a name that is not on the list, or for the agent's own default,
    those that all its models take."""
    models = offers(agent)
    if model in models:
        return models[model]
    every = list(models.values())
    return tuple(e for e in every[0] if all(e in levels for levels in every)) if every else ()


# --- the choice ----------------------------------------------------------------------------------


def names(word: str) -> bool:
    """Whether a word is an agent, or a model or level that one of them offers."""
    word = word.lower()
    return word in (*NAMES, ANY) or any(word == m or word in levels for a in NAMES
                                        for m, levels in offers(a).items())  # fmt: skip


def _file():
    return Workspace().home / "agent.json"


def chosen() -> dict:
    """agent, model and effort; None where the person left it open."""
    try:
        got = json.loads(_file().read_text())
    except (OSError, ValueError):
        got = {}
    if not isinstance(got, dict) or got.get("agent") not in NAMES:
        got = {}
    return {k: got.get(k) for k in ("agent", "model", "effort")}


def choose(agent: str | None, model: str | None = None, effort: str | None = None) -> dict:
    """Keep a choice. Raises AgentError for something this agent does not have."""
    if agent in (None, ANY):
        if model or effort:
            raise AgentError("a model or an effort belongs to one agent: name it first")
        _file().unlink(missing_ok=True)
        return chosen()
    if agent not in NAMES:
        raise AgentError(f"unknown agent '{agent}'; choose from {', '.join(NAMES)} or {ANY}")
    if not shutil.which(agent):
        raise AgentError(f"{NAMES[agent]} is not installed on this computer. To get it, type this "
                         f"in another terminal window:\n    {GET[agent]}")  # fmt: skip
    listed = offers(agent)
    full_name = agent == "claude" and str(model).startswith("claude-")
    if model and listed and model not in listed and not full_name:
        raise AgentError(f"{NAMES[agent]} does not name a model '{model}'; "
                         f"choose from {', '.join(listed)}")  # fmt: skip
    fits(agent, model, effort)
    _file().write_text(json.dumps(dict(agent=agent, model=model, effort=effort)))
    return chosen()


def fits(agent: str, model: str | None, effort: str | None) -> None:
    if model and model.startswith("-"):
        raise AgentError(f"'{model}' is not a model")
    known = efforts(agent, model)
    if effort and effort not in known:
        which = f"{NAMES[agent]}{f' with {model}' if model else ''}"
        if not known:
            raise AgentError(f"{which} takes no effort level here")
        raise AgentError(f"{which} has no effort '{effort}'; choose from {', '.join(known)}")


def read(words: list[str]) -> dict:
    """`claude opus high`, `codex high`, `opus`, `high` or `any`: what is left out stays as it is,
    except that another agent starts with its own model and effort."""
    now, rest = chosen(), list(words)
    first = rest[0].lower()
    if first == ANY and len(rest) == 1:
        return choose(None)
    if first in NAMES:
        now = dict(agent=first, model=None, effort=None)
        rest = rest[1:]
    elif now["agent"] is None or first not in offers(now["agent"]):
        owner = next((a for a in NAMES if first in offers(a)), now["agent"])
        if owner is None:
            raise AgentError("name the agent first, such as: ont use claude opus high")
        if owner != now["agent"]:
            now = dict(agent=owner, model=None, effort=None)
    typed = None
    if rest and rest[-1].lower() in {e for some in offers(now["agent"]).values() for e in some}:
        now["effort"] = typed = rest.pop().lower()
    if len(rest) > 1:
        raise AgentError("write it as: ont use claude opus high")
    if rest:
        now["model"] = rest[0]
        if not typed and now["effort"] not in efforts(now["agent"], now["model"]):
            now["effort"] = None  # the new model does not have the old level
    return choose(**now)


def label(c: dict) -> str:
    """A choice, or what a run says about itself, in a few words."""
    if not c.get("agent"):
        return "whichever AI is ready"
    effort = f"{c['effort']} effort" if c.get("effort") else None
    parts = [NAMES[c["agent"]], c.get("model"), effort]
    return ", ".join(p for p in parts if p)


def settle(a: argparse.Namespace, budget: float) -> tuple[list[tuple[str, str | None]], str | None]:
    """The agents for a run and their effort: from the options, or else what the person chose.
    Fills in `a.budget`, from this usual one, when it was not given."""
    mine = chosen() if not (a.agent or a.model) else dict.fromkeys(("agent", "model", "effort"))
    wanted = a.agent or ([mine["agent"]] if mine["agent"] else None)
    picks = agents.pick(wanted, a.model or mine["model"], a.pay_per_use)
    effort = a.effort or mine["effort"]
    if a.effort:
        if len(a.agent or []) > 1:
            raise AgentError("an effort level belongs to one agent")
        picks = picks[:1]
        fits(*picks[0], effort)
    if a.budget is None:
        a.budget = budget * MORE.get(effort, 1)
    return picks, effort


# --- what they used ------------------------------------------------------------------------------


def spent(ws: Workspace, days: float = 7) -> dict[str, dict]:
    """What each agent used in the runs of the last days: only runs started from here."""
    return add_up(talk.used(ws, time.time() - days * DAY))


def add_up(used: list[dict]) -> dict[str, dict]:
    out = {}
    for u in used:
        one = out.setdefault(u["by"], dict(runs=0, silent=0, read=0, wrote=0, seconds=0.0))
        one["runs"] += 1
        one["seconds"] += u["seconds"]
        if u["read"] is None:
            one["silent"] += 1
        else:
            one["read"] += u["read"]
            one["wrote"] += u["wrote"]
        one["last"] = u
    for one in out.values():
        if one["silent"] == one["runs"]:
            one["read"] = one["wrote"] = None
    return out


def count(n: int) -> str:
    return f"{n:,}" if n < 10_000 else f"{n / 1000:,.0f}k" if n < 1e6 else f"{n / 1e6:,.1f}M"


def tokens(u: dict) -> str:
    if u["read"] is None:
        return f"{NAMES[u['by']]} did not say what it used"
    return f"read {count(u['read'])} tokens, wrote {count(u['wrote'])}"


def total(agent: str, one: dict | None, days: int = 7) -> str:
    """What `spent` found for an agent, in a sentence."""
    if one is None:
        return f"nothing in the last {days} days"
    runs = f"{one['runs']} run{'s' * (one['runs'] != 1)} in the last {days} days"
    if one["read"] is None:
        return f"{runs}; {NAMES[agent]} did not say how many tokens"
    missing = f"; {one['silent']} did not say" if one["silent"] else ""
    return f"{runs}: read {count(one['read'])} tokens, wrote {count(one['wrote'])}{missing}"


def receipt(u: dict) -> str:
    """One line under an answer: who gave it and what it took."""
    model = u["model"] or ""
    who = model if model.startswith(u["by"]) else label(dict(agent=u["by"], model=model))
    effort = f"{u['effort']} effort" if u["effort"] else None
    took = f"{max(1, round(u['seconds']))} s"
    used = None if u["read"] is None else f"{count(u['read'] + u['wrote'])} tokens"
    return ", ".join(x for x in (who, effort, took, used) if x)
