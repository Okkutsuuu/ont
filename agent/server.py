"""MCP server: the agent tools for Claude, ChatGPT and any other MCP client."""

from __future__ import annotations

import functools
import json

from mcp.server.mcpserver import Image, MCPServer
from mcp.types import ToolAnnotations

from agent import blind, board, outside, talk, team  # noqa: F401  (board and outside add their tools to TOOLS)
from agent.tools import HOW_TO_USE, TOOLS
from engine.research import DISCLAIMER
from paper import tools as paper

READS_WEB = {
    "price_history",
    "fetch_dataset",
    "company_facts",
    "insider_purchases",
    "fetch_series",
    "get_picture",
    "find_code",
    *paper.NAMES,
}
WRITES = {"demo_dataset", "fetch_dataset", "import_dataset", "test_idea", "fetch_series",
          "get_picture", "record_reading", "propose_idea", "run_proposal", "decide_idea",
          "check_tracked", *paper.WRITES}  # fmt: skip


def _with_picture(fn):
    """The agent gets the picture itself next to the facts about it."""

    @functools.wraps(fn)
    def run(*args, **kwargs) -> list:
        out = fn(*args, **kwargs)
        return [json.dumps(out)] + ([Image(out["picture_file"])] if "picture_file" in out else [])

    run.__annotations__ = {k: v for k, v in fn.__annotations__.items() if k != "return"}
    return run


@functools.wraps(blind.blind_questions)
def _with_charts(ticket: str, page: int = 1) -> list:
    out = blind.blind_questions(ticket, page)
    parts = []
    for q in out.pop("questions", []):
        files = q.pop("pictures")
        parts += [json.dumps(q), *(Image(f) for f in files)]
    return [*parts, json.dumps(out)]


_with_charts.__annotations__["return"] = list


def build(role: str = "all", line: talk.Line | None = None, trades: bool = True) -> MCPServer:
    """`proposer` leaves out the tools that test, so a proposer cannot try until it fits. Only
    `all`, the agent the person talks with, gets the paper account, and it cannot place a trade.

    line: the agent's end of the conversation with the person, when it works in a run.
    trades: False leaves the paper account out, also for `all`."""
    trades = trades and role == "all"
    if role == "blind":  # an agent in a blind test gets its questions and nothing else
        server = MCPServer("Blind test", instructions=DISCLAIMER)
        server.tool("blind_questions", structured_output=False)(_with_charts)
        server.tool("blind_submit")(blind.blind_submit)
        return server
    talk = [paper.HOW_TO_TALK] if trades else []
    server = MCPServer("Ontivum", instructions="\n\n".join([*talk, DISCLAIMER, HOW_TO_USE]))
    for name, fn in TOOLS.items():
        if role == "proposer" and name in team.ORCHESTRATOR_ONLY:
            continue
        if not trades and name in paper.NAMES:
            continue
        if role == "orchestrator" and name == "test_idea":  # run_proposal knows who saw lessons
            continue
        fn = line.carry(fn) if line else fn
        shown = name == "get_picture"
        server.tool(name, structured_output=False if shown else None, annotations=ToolAnnotations(
            read_only_hint=name not in WRITES, destructive_hint=False,
            open_world_hint=name in READS_WEB))(_with_picture(fn) if shown else fn)  # fmt: skip

    if line:
        for fn in (line.read_messages, line.answer_person, line.ask_person):
            server.tool(fn.__name__)(fn)

    @server.prompt()
    def proposer(agent: str, angle: str, dataset: str) -> str:
        """Propose ideas for the team's board."""
        return team.PROPOSER.format(agent=agent, lens=angle, dataset=dataset, ideas=3)

    @server.prompt()
    def orchestrator() -> str:
        """Test and track the ideas on the team's board."""
        return team.ORCHESTRATOR.format(ideas=3)

    return server
