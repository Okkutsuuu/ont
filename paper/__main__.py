"""python -m paper account | trades | waiting | confirm [ticket] | decline <ticket>"""

from __future__ import annotations

import argparse
import getpass
import shutil
import sys
import textwrap

from agent.workspace import Workspace
from paper import broker, trades
from paper.broker import PaperAccount, PaperError

WHERE = "Use the keys of your PAPER account: alpaca.markets, switch to Paper, then API keys."


def connect_with(key: str, secret: str) -> str:
    """Try the keys, then keep them. Returns what to tell the person."""
    key, secret = broker.check_keys(key, secret)
    account = PaperAccount((key, secret)).account()  # try them before saving
    broker.save_keys(key, secret)
    return (f"Connected. The paper account holds {trades.usd(float(account['equity']))} of pretend "
            "money.")  # fmt: skip


def connect() -> int:
    print(f"{WHERE}\nThey go into your Mac's Keychain. Nothing shows while you paste.")
    print(connect_with(getpass.getpass("Key ID: "), getpass.getpass("Secret key: ")))
    return 0


def confirm(ws: Workspace, ticket: str | None) -> int:
    """A yes is typed by a person at a keyboard, so this refuses input from another program."""
    if not sys.stdin.isatty():
        print("only a person at the keyboard can say yes to a trade", file=sys.stderr)
        return 2
    found = [t for t in trades.waiting(ws) if ticket in (None, t["ticket"])]
    if not found:
        print("No ticket is waiting. A ticket lasts 15 minutes; ask for a new one.")
        return 1
    wide = min(96, shutil.get_terminal_size().columns)
    print("\n".join(textwrap.fill(x, wide) for x in found[0]["says"].split("\n")))
    said = input("\nDo this on the paper account? Type yes or no: ").strip().lower()
    if said in ("no", "n"):
        print(trades.decline(ws, found[0]["ticket"])["says"])
        return 0
    if said != "yes":
        print("Nothing was done. Only the whole word yes does it; the trade waits 15 minutes.")
        return 0
    got = trades.confirm(ws, found[0]["ticket"])
    print(got.get("says") or got["error"])
    return 1 if "error" in got else 0


def show(ws: Workspace) -> int:
    got = trades.sync(ws)
    for line in got.get("says", []):
        print(line)
    for line in [*got.get("problems", []), *([got["error"]] if "error" in got else [])]:
        print(f"Problem: {line}", file=sys.stderr)
    rows = trades.trades(ws)
    for r in rows:
        when = f"{r['bought'] or 'not yet'} to {r['sold'] or 'now'}"
        print(f"{r['stock']:6} {r['shares']:>6g}  {when:26} {trades.outcome(r)}")
        for x in r["exits"]:
            print(f"       {x['says']}" + (" (only while Ontivum is open)"
                                           if x["held_by"] == "ontivum" else ""))  # fmt: skip
    print(trades.NOTE if rows else "No paper trades yet.")
    return 1 if "error" in got else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m paper", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("account", help="connect your free Alpaca paper account")
    sub.add_parser("trades", help="ask Alpaca what changed, then list wins and losses")
    sub.add_parser("waiting", help="tickets that wait for your answer")
    yes = sub.add_parser("confirm", help="read a ticket and say yes or no")
    yes.add_argument("ticket", nargs="?")
    no = sub.add_parser("decline", help="throw a ticket away")
    no.add_argument("ticket")
    a, ws = ap.parse_args(argv), Workspace()
    try:
        if a.cmd == "account":
            return connect()
        if a.cmd == "confirm":
            return confirm(ws, a.ticket)
        if a.cmd == "trades":
            return show(ws)
    except (PaperError, KeyboardInterrupt) as err:
        print(str(err) or "stopped", file=sys.stderr)
        return 1
    if a.cmd == "decline":
        got = trades.decline(ws, a.ticket)
        print(got.get("says") or got["error"])
        return 1 if "error" in got else 0
    for t in trades.waiting(ws):
        print(f"{t['ticket']}\n{t['says']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
