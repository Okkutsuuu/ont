"""Stands in for the `claude` command in the tests. It starts the real MCP server the way Claude
Code does, works for a while by reading the saved tests again and again, and answers messages.

FAKE_CLAUDE_STEPS is how many times it looks, 0.1 seconds apart. No account, no network."""

import asyncio
import json
import os
import sys

from mcp import Client, StdioServerParameters


async def work(server: dict) -> str:
    steps, heard = int(os.environ.get("FAKE_CLAUDE_STEPS", "3")), []
    params = StdioServerParameters(
        command=server["command"], args=server["args"], env=server["env"]
    )

    async with Client(params) as c:

        async def call(name: str, **args) -> dict:
            return json.loads((await c.call_tool(name, args)).content[0].text)

        for _ in range(steps):
            out = await call("list_runs")
            if "error" in out:
                return f"Stopped. {out['error']}"
            for text in out.get("message_from_person", []):
                heard.append(text)
                if text == "ask me":
                    got = await call("ask_person", question="Shall I run one more test?")
                    text = f"you said {got['message_from_person'][0]}"
                await call("answer_person", text=f"Heard: {text}")
            await asyncio.sleep(0.1)
    return f"Done. Messages: {len(heard)}."


if sys.argv[1:] == ["auth", "status"]:
    print(json.dumps(dict(loggedIn=True, authMethod="claude.ai")))
else:
    if file := os.environ.get("FAKE_CLAUDE_PROMPTS"):
        with open(file, "a") as f:
            f.write(json.dumps(sys.stdin.read()) + "\n")
    config = json.loads(sys.argv[sys.argv.index("--mcp-config") + 1])
    words = asyncio.run(work(config["mcpServers"]["ont"]))
    print(json.dumps(dict(type="result", result=words)))
