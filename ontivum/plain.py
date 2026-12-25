"""The plain look: lines for a normal terminal, a file or another program.

Each function takes what ontivum/views.py returns and gives text back. Colour is only a hint: a win
or a loss always has its arrow, its word and its sign.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import textwrap
from datetime import UTC, date, datetime

from agent import agents as all_agents
from agent import choice
from agent.workspace import terminal_safe
from engine.ideas import EXIT_PARAMS, IDEAS
from ontivum import commands

NOTICE = "Simulated trades only. Not financial advice, at your own risk."
WARNING = (  # the website quotes it word for word; a changed warning has to be accepted again
    "This is an experiment.",
    "Ontivum is an experimental research tool. It can be wrong.",
    "This is not financial advice, and we are not financial advisors.\n"
    "We don't encourage you to trade, and we don't promise any profit.\n"
    "Every trade is simulated or made with pretend money on a paper account.\n"
    "A paper trade needs your yes. It never places an order with real money.",
    "If you trade with real money, you can lose it. What you do with this tool is your decision, "
    "at your own risk.",
    "Type yes if you understand and accept the risk.",
)
WHAT = ("It tests stock ideas on past prices and says whether they beat luck. It does not tell you "
        "what to buy, and it can't know what a price will do next.")  # fmt: skip
WIN, LOSS = "#2CC98B", "#F2D14B"
SIGNS = {"win": ("▲ win", WIN), "loss": ("▼ loss", LOSS), "even": ("= even", ""),
         "open": ("● open", ""), "waiting": ("○ waiting", ""),
         "unknown": ("? unknown", "")}  # fmt: skip
WHY = {"time": "time was up", "stop": "hit the stop", "delisted": "delisted"}
VERDICTS = {
    "positive_in_backtest": "beat luck",
    "no_reliable_edge": "could be luck",
    "negative_in_backtest": "did worse",
    "not_enough_data": "too few trades",
}
MEANING = {
    "positive_in_backtest": "Its trades did better than {other}, by more than luck explains. It "
    "can still fail on new prices.",
    "no_reliable_edge": "Its trades did about as well as {other}, so it adds nothing you can count "
    "on.",
    "negative_in_backtest": "Its trades did worse than {other}, by more than bad luck explains.",
    "not_enough_data": "Treat it as unknown.",
}
STATES = {"proposed": "waiting", "tested": "tested", "tracking": "tracked on paper",
          "closed": "closed"}  # fmt: skip


# --- words and numbers, shared with the full-screen look -----------------------------------------


def name(idea: str) -> str:
    return idea.replace("_", " ")


def day(iso: str, year: bool = True) -> str:
    d = date.fromisoformat(iso)
    return f"{d.day:>2} {d:%b %Y}" if year else f"{d.day:>2} {d:%b}"


def month(iso: str) -> str:
    return f"{date.fromisoformat(iso):%b %Y}"


def money(x: float, sign: bool = True) -> str:
    x = round(x, 2)
    return f"{'-' if x < 0 else '+' if sign and x else ''}${abs(x):,.2f}"


def pct(x: float | None, digits: int = 1) -> str:
    if x and round(x, digits + 2) == 0:  # a loss that shows as 0.0% looks like a mistake
        digits += 1
    return "none" if x is None else f"{x:+.{digits}%}"


def count(n: int, what: str) -> str:
    return f"{n:,} {what}{'' if n == 1 else 'es' if what.endswith('s') else 's'}"


def score(t: dict) -> str:
    return f"{count(t['wins'], 'win')}, {count(t['losses'], 'loss')}"


def prices(test: dict) -> str:
    return f"{test['dataset']}, {'made-up' if test['synthetic'] else 'real'} prices"


def market(test: dict) -> str:
    """What the idea is compared with, by a name that says something."""
    return "the whole made-up market" if test["synthetic"] else \
        {"SPY": "the whole market, SPY,"}.get(test["benchmark"], test["benchmark"])  # fmt: skip


def which_stocks(test: dict) -> str:
    """demo, 12 made-up stocks; or my-stocks, 2 real stocks, AAPL and MSFT."""
    names, kind = test["symbols"], "made-up" if test["synthetic"] else "real"
    few = f", {' and '.join(filter(None, (', '.join(names[:-1]), names[-1])))}" \
        if len(names) < 7 and not test["synthetic"] else ""  # fmt: skip
    return f"{test['dataset']}, {count(len(names), f'{kind} stock')}{few}"


def verdict(test: dict) -> str:
    """The answer, as one sentence that comes before any number."""
    idea = name(test["idea"]).capitalize()
    return {
        "positive_in_backtest": f"{idea} beat luck on past prices.",
        "no_reliable_edge": f"{idea} could be just luck.",
        "negative_in_backtest": f"{idea} did badly, and not by bad luck.",
        "not_enough_data": f"{idea} made too few trades to tell.",
    }[test["verdict"]]


def other(test: dict) -> str:
    """What every trade was held against."""
    return {"same stocks": "the same stocks on average", "": "not trading at all"}.get(
        test["against"], f"just holding {test['against']}")  # fmt: skip


def judgement(test: dict) -> str:
    """What it made next to doing nothing clever, and what that is worth."""
    start, held = test["start_usd"], test["benchmark_profit_usd"]

    def went(x: float) -> str:
        return f"{'shrank' if x < start else 'grew'} to {money(x, False)}"

    said = f"With this idea, ${start:,.0f} {went(test['account_usd'])} after costs."
    if held is not None:
        said += f" Just holding {market(test)} instead: {money(start + held, False)}."
    said += " " + MEANING[test["verdict"]].format(other=other(test))
    return said + " The prices are made up, so this says nothing about real stocks." * \
        test["synthetic"]  # fmt: skip


def idle(test: dict) -> str:
    """How much of the money did anything, which explains most of the gap to just holding."""
    part = test["average_invested"]
    return f"On average {part:.0%} of the money was in stocks. The rest waited as cash." \
        if part < 0.9 else ""  # fmt: skip


def why(test: dict) -> str:
    """The numbers behind the verdict: how far off the average trade was, and how far luck goes."""
    off, luck = test["edge"]["mean"], test["luck"]
    if luck is None:
        return ""
    digits = 1 if f"{abs(off):.1%}" != f"{luck:.1%}" else 2
    return (f"How that is judged: an average trade did {abs(off):.{digits}%} "
            f"{'better' if off >= 0 else 'worse'} than {other(test)} over the same days. Luck "
            f"alone can make that {luck:.{digits}%} either way, so this is "
            f"{'more than luck' if abs(off) > luck else 'within luck'}.")  # fmt: skip


def stricter(test: dict) -> str:
    """Why every further try raises the bar."""
    n, luck, first = test["counted_tries"], test["luck"], test["first_luck"]
    said = (f"Settings tried on these prices so far: {n}. The more you try, the more likely one "
            "looks good by luck, so each new one is judged more strictly.")  # fmt: skip
    if n > 1 and luck is not None:
        said += (f" After one try luck could explain {first:.2%}, after {n} it could explain "
                 f"{luck:.2%}.")  # fmt: skip
    return said


def before(said: str | None) -> str:
    """Why the same test can read differently than it did."""
    return f"This first said \"{VERDICTS[said]}\". More was tried since, and the more you try, " \
           "the more often luck alone gives a result like this." if said else ""  # fmt: skip


def ago(iso: str) -> str:
    """When something happened, the way a person says it."""
    at = datetime.fromisoformat(iso)
    at = (at if at.tzinfo else at.replace(tzinfo=UTC)).astimezone()
    days = (datetime.now().astimezone().date() - at.date()).days
    if days < 1:
        return f"today {at:%H:%M}"
    return f"yesterday {at:%H:%M}" if days == 1 else f"{at.day} {at:%b %Y}"


# --- lines ---------------------------------------------------------------------------------------


def coloured() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return bool(os.environ.get("FORCE_COLOR")) or (
        sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    )


def paint(text: str, colour: str) -> str:
    if not colour or not coloured():
        return text
    r, g, b = (int(colour[i : i + 2], 16) for i in (1, 3, 5))
    return f"\x1b[38;2;{r};{g};{b}m{text}\x1b[0m"


def width() -> int:
    """How wide a line may be here. A file or a pipe has no width of its own."""
    if not (os.environ.get("COLUMNS") or sys.stdout.isatty()):
        return 100
    return max(30, shutil.get_terminal_size().columns)


def table(head: list[str], rows: list[list], right: str = "", spare: tuple[str, ...] = ()) -> str:
    """Columns as wide as their longest cell. right: one letter per column, r for numbers.
    spare: the columns to leave out, in this order, when the window is too narrow for all.

    A cell can be (text, colour); the colour does not count for the width."""
    right = right.ljust(len(head), "l")
    cells = [[c if isinstance(c, tuple) else (str(c), "") for c in r] for r in [head, *rows]]
    for name in spare:
        if sum(max(len(r[i][0]) for r in cells) + 2 for i in range(len(cells[0]))) - 2 <= width():
            break
        at = [c[0] for c in cells[0]].index(name)
        cells = [r[:at] + r[at + 1 :] for r in cells]
        right = right[:at] + right[at + 1 :]
    wide = [max(len(r[i][0]) for r in cells) for i in range(len(cells[0]))]
    lines = []
    for r in cells:
        out = [paint(t.rjust(w) if right[i : i + 1] == "r" else t.ljust(w), c)
               for i, ((t, c), w) in enumerate(zip(r, wide, strict=True))]  # fmt: skip
        lines.append("  ".join(out).rstrip())
    return "\n".join(lines)


def inside() -> bool:
    """Whether the full screen shows this. It has its own way to say what is next."""
    return bool(os.environ.get("ONT_INSIDE"))


def here(text: str) -> str:
    """Words written for a normal terminal, for somebody who is inside already: `demo`, not
    `ont demo`. Only an update has to be typed outside."""
    return re.sub(r"`ont (?!update)", "`", text)


def wrap(text: str, inset: int = 0) -> str:
    if inside():  # it breaks its lines itself
        return " " * inset + here(text)
    text = re.sub(r"`[^`]+`", lambda m: m[0].replace(" ", "\0"), text)  # one piece, to copy
    return textwrap.fill(text, min(96, width()), initial_indent=" " * inset,
                         subsequent_indent=" " * inset).replace("\0", " ")  # fmt: skip


def wrapped(text: str) -> str:
    """Several lines, each no wider than the window. An indented one is there to be copied, and
    one with gaps is a row of a table."""
    return "\n".join(wrap(x) if len(x) > width() and x[0] != " " and "  " not in x.strip() else x
                     for x in terminal_safe(text).split("\n"))  # fmt: skip


def home(v: dict) -> str:
    rows = []
    for d in v["datasets"]:
        kind = "made-up stock" if d["synthetic"] else "stock"
        rows.append(["prices", f"{d['dataset']}, {count(len(d['symbols']), kind)}, "
                               f"{d['first_bar'][:4]} to {d['last_bar'][:4]}"])  # fmt: skip
    if v["newest"]:
        test, t = v["newest"]["test"], v["newest"]["totals"]
        rows += [["tests", f"{v['tests']} saved"],
                 ["newest", f"{name(test['idea'])} on {test['dataset']}: "
                            f"{VERDICTS[test['verdict']]}"],
                 ["trades", f"{score(t)}, {money(t['profit_usd'])} after costs"]]  # fmt: skip
    board = [f"{n} {STATES[s]}" for s, n in v["board"].items() if n]
    rows += [["ideas", ", ".join(board)]] if board else []
    body = "\n".join(f"  {a:8}{b}" for a, b in rows) or "  Nothing here yet."
    after = ("Next: `ont trades` shows every win and loss, `ont test breakout` tries an idea."
             if v["datasets"] else
             "Start with `ont demo`: made-up prices, nothing to sign up for.")  # fmt: skip
    if inside():
        return body
    return (f"Is this stock idea real, or just luck?\n\n{body}\n\n{wrap(after)}\n"
            "`ont help` lists everything.")  # fmt: skip


def trades(v: dict) -> str:
    test, t, shown = v["test"], v["totals"], v["shown"]
    out = [paint(verdict(test), "#FFFFFF"), "", wrap(f"{judgement(test)} {score(t).capitalize()}."),
           *([wrap(before(v["said_before"]))] if v["said_before"] else []), "",
           f"{prices(test).capitalize()}, {test['kind']}, {day(test['first_day']).strip()} to "
           f"{day(test['last_day']).strip()}", ""]  # fmt: skip
    if v["trades"]:
        rows = []
        for x in v["trades"]:
            sign, colour = SIGNS[x["result"]]
            rows.append([x["stock"], day(x["bought"]), day(x["sold"]), (sign, colour),
                         (pct(x["return"]), colour), money(x["money_usd"]),
                         WHY[x["why_sold"]]])  # fmt: skip
        out.append(table(["Stock", "Bought", "Sold", "Result", "Return", "Money", "Why it sold"],
                         rows, "llllrrl", ("Why it sold", "Bought", "Money", "Sold")))  # fmt: skip
        out.append("")
    if len(v["trades"]) < shown["trades"]:
        out.append(f"These are the newest {len(v['trades'])} of {shown['trades']:,}. "
                   "Add --all to see every one.")  # fmt: skip
    if shown["trades"] < t["trades"]:
        out.append(f"{v['about'].capitalize()}: {score(shown)}, {money(shown['profit_usd'])}.")
    if t["trades"]:
        out.append(f"All {t['trades']}: average win {pct(t['average_win'])}, average loss "
                   f"{pct(t['average_loss'])}, best {pct(t['best'])}, worst {pct(t['worst'])}, "
                   f"{money(t['costs_usd'], False)} paid in costs.")  # fmt: skip
    return "\n".join(out)


def gain(row: dict) -> tuple[str, str, str]:
    """Return, money and colour of a paper trade; one that is still open has a colour, but only its
    word says whether it is a win."""
    if row["money_usd"] is None:
        return "", "", ""
    colour = WIN if row["money_usd"] > 0 else LOSS if row["money_usd"] < 0 else ""
    return pct(row["return"]), money(row["money_usd"]), colour


def exit_rule(x: dict) -> str:
    return x["says"] + (" Only while ontivum is open." if x["held_by"] == "ontivum" else "")


NO_PAPER_YET = "No paper trades yet. Type `ont buy 5 AAPL` to write one down."
NO_PAPER = ("No paper trades yet. Type `ont account` to connect your free Alpaca paper account. "
            "Then type `ont buy 5 AAPL` to write one down.")  # fmt: skip


def paper(v: dict) -> str:
    out = [f"Problem: {p}" for p in v["problems"]] + v["news"]
    out += [""] if out else []
    if not v["trades"]:
        out.append(wrap(NO_PAPER_YET if v["connected"] else NO_PAPER))
    else:
        t, rows = v["totals"], []
        out += [f"Paper trades, pretend money. {score(t)}, {money(t['profit_usd'])}. "
                f"{t['open']} still open, {money(t['open_profit_usd'])} so far.", ""]  # fmt: skip
        for x in v["trades"]:
            back, made, colour = gain(x)
            rows.append([x["stock"], f"{x['shares']:g}", day(x["bought"]) if x["bought"] else "",
                         day(x["sold"]) if x["sold"] else "", SIGNS[x["result"]], (back, colour),
                         made, x["why_sold"] or ""])  # fmt: skip
        out.append(table(["Stock", "Shares", "Bought", "Sold", "Result", "Return", "Money",
                          "Why it sold"], rows, "lrlllrrl",
                         ("Why it sold", "Bought", "Shares", "Sold")))  # fmt: skip
        for x in v["trades"]:
            rules = [exit_rule(e) for e in x["exits"]] + ([x["problem"]] if x["problem"] else [])
            if x["result"] in ("open", "waiting"):
                out += ["", *(f"{x['stock']}: {r}" for r in rules or ["No exit rule."])]
    n = len(v["waiting_for_you"])
    if n:
        out += ["", f"{count(n, 'trade')} wait{'s' if n == 1 else ''} for your yes: "
                    "`ont confirm`. Nothing is ordered before that."]  # fmt: skip
    return "\n".join(out)


def periods(v: dict) -> str:
    test, t = v["test"], v["totals"]
    out = [paint(verdict(test), "#FFFFFF"), "", wrap(f"{judgement(test)} {score(t).capitalize()}."),
           *(wrap(x) for x in (idle(test), why(test), before(v["said_before"])) if x), "",
           f"What was tested, on {which_stocks(test)}:",
           wrap(commands.in_words(test["idea"]))]  # fmt: skip
    each = [p["settings"] for p in v["periods"]]
    same = all(x == each[0] for x in each)
    if same and each:
        out.append(wrap(f"Settings: {commands.settings(each[0])}."))
    if len(test["settings_tried"]) > 1:
        out.append(wrap("The settings of each period were picked on the years before it, never on "
                        "it."))  # fmt: skip
    moving = [k for k in (each[0] if each else {}) if len({x[k] for x in each}) > 1]
    rows = [[f"{day(p['first_day'])} to {day(p['last_day'])}", p["wins"], p["losses"],
             pct(p["account_return"]),
             commands.settings({k: p["settings"][k] for k in moving})]
            for p in v["periods"]]  # fmt: skip
    head = ["Period", "Wins", "Losses", "After costs", "Settings"]
    if same:
        head, rows = head[:-1], [r[:-1] for r in rows]
    return "\n".join([
        *out, "", table(head, rows, "lrrr", () if same else ("Settings",)), "",
        wrap(stricter(test)),
        *(["", wrap("Type `ont trades` to see each win and loss, or `ont screen "
                    f"{name(test['idea'])}` for the stocks that match right now.")]
          if not inside() else [])])  # fmt: skip


def own_settings(test: dict) -> str:
    """The settings of a test that are not the usual ones."""
    mine = commands.changed(test["idea"], test["settings"])
    return f"best of {len(test['settings_tried'])}, each year" if test["settings_vary"] else \
        commands.settings(mine) if mine else "standard"  # fmt: skip


def runs(v: dict) -> str:
    if not v["tests"]:
        return "No tests yet. `ont test breakout` makes one, on `ont demo` prices or your own."
    rows = []
    for i, r in enumerate(v["tests"], 1):
        rows.append([i, ago(r["created_at"]), name(r["idea"]), own_settings(r), r["dataset"],
                     VERDICTS[r["verdict"]], r["totals"]["wins"], r["totals"]["losses"],
                     money(r["totals"]["profit_usd"])])  # fmt: skip
    return "\n".join([
        table(["", "When", "Idea", "Settings", "Prices", "Verdict", "Wins", "Losses", "Money"],
              rows, "rlllllrrr", ("Prices", "Settings", "When", "Losses", "Wins")), "",
        wrap("Type `ont trades 2` to open the second one, or `ont trades` for the newest."),
    ])  # fmt: skip


def arrow(change: float) -> tuple[str, str]:
    """A price's change with its arrow and sign. Not a win or a loss: nobody traded."""
    return f"{'▲' if change >= 0 else '▼'} {pct(change)}", WIN if change >= 0 else LOSS


def fall(v: dict) -> str:
    """The worst that somebody who held the stock had to sit through."""
    f = v["fall"]
    if not f:
        return ""
    ended = f"It was back up in {month(f['back'])}." if f["back"] else "It is not back up yet."
    return (f"Biggest fall: {abs(f['share']):.0%}, from {month(f['since'])} to "
            f"{month(f['until'])}. {ended}")  # fmt: skip


def side_by_side(many: list[dict]) -> str:
    """Several stocks, one column each."""
    names = [v["stock"] for v in many]
    change = [{y["year"]: y["change"] for y in v["years"]} for v in many]
    rows = [[y, *(arrow(c[y]) if y in c else "" for c in change)]
            for y in sorted({y for c in change for y in c})]  # fmt: skip
    falls = [v["fall"] or {} for v in many]
    deepest = min((f.get("share", 0) for f in falls), default=0)
    whole = [[v["stock"], f"{month(v['first'])} to {month(v['last'])}", arrow(v["change"]),
              *((f"▼ {abs(f['share']):.0%}{', the biggest' if f['share'] == deepest else ''}",
                 f"{month(f['since'])} to {month(f['until'])}",
                 month(f["back"]) if f["back"] else "not yet") if f else ("none", "", ""))]
             for v, f in zip(many, falls, strict=True)]  # fmt: skip
    return "\n".join([
        table(["Stock", "Time", "Change", "Biggest fall", "When it fell", "Back up"], whole,
              "llrlll", ("Time", "Back up", "When it fell")), "",
        table(["Year", *names], rows, "l" + "r" * len(names)), "",
                      wrap(f"Prices: {many[0]['source']}. {many[0]['note']}")])  # fmt: skip


def history(v: dict) -> str:
    rows = []
    for y in v["years"]:
        part = f"from {month(v['first'])}" if y is v["years"][0] and v["starts_late"] else \
            "" if y is not v["years"][-1] or not v["ends_early"] else \
            "so far" if y["year"] == date.today().year else f"until {month(v['last'])}"  # fmt: skip
        rows.append([y["year"], f"{y['start']:,.2f}", f"{y['end']:,.2f}", arrow(y["change"]),
                     f"{y['low']:,.2f}", f"{y['high']:,.2f}", part])  # fmt: skip
    words, colour = arrow(v["change"])
    whole = f"{v['stock']} from {month(v['first'])} to {month(v['last'])}: "
    return "\n".join([
        whole + paint(words, colour) + f", from ${v['start']:,.2f} to ${v['end']:,.2f}.",
        *([wrap(fall(v))] if v["fall"] else []),
        wrap(f"In dollars a share, until {day(v['last']).strip()}. Prices: {v['source']}."), "",
        table(["Year", "Start", "End", "Change", "Low", "High", ""], rows, "lrrrrrl",
              ("", "Low", "High", "Start")), "",
        wrap(v["note"])])  # fmt: skip


def agents(v: dict) -> str:
    out = [f"Who answers: {choice.label(v['chosen'])}", ""]
    ready = dict(zip((r["agent"] for r in v["agents"]),
                     all_agents.table(v["agents"]).splitlines(), strict=True))  # fmt: skip
    for r in v["agents"]:
        out.append(ready[r["agent"]])
        if r["installed"]:
            names = ", ".join(r["models"]) or "it did not name its models"
            levels = list(dict.fromkeys(e for some in r["models"].values() for e in some))
            fewer = [m for m, some in r["models"].items() if len(some) < len(levels)]
            few = f" (fewer for {', '.join(fewer)})" if fewer and len(fewer) < 4 else ""
            for what, said in (
                ("models", names),
                ("effort", ", ".join(levels) + few or "no levels to pick"),
                ("used", choice.total(r["agent"], r["used"], v["days"])),
            ):
                out += textwrap.wrap(said, min(96, width()), initial_indent=f"  {what:8}",
                                     subsequent_indent=" " * 10)  # fmt: skip
        elif r["installed"] is False:
            out.append(f"  get it  {all_agents.GET[r['agent']]}")
        out.append("")
    out += ["Change it with, for example: `ont use claude opus high`",
            wrap("Used counts only what was started from here. The plan counts everything you do "
                 "with that agent.")]  # fmt: skip
    return "\n".join(out)


def data(v: dict) -> str:
    if not v["datasets"]:
        return (
            "No prices yet. `ont demo` makes some up, `ont stocks AAPL MSFT` downloads real ones."
        )
    return table(
        ["Name", "Prices", "Stocks", "From", "To"],
        [[d["dataset"], "made-up" if d["synthetic"] else "real", len(d["symbols"]),
          day(d["first_bar"]), day(d["last_bar"])] for d in v["datasets"]], "llr")  # fmt: skip


def meaning(setting: str, param=None, said: str = "") -> str:
    """What a setting does, and how far it goes."""
    far = commands.limits(setting, param)
    return commands.MEANS.get(setting, said) + (f" ({far})" if far else "")


def ideas(v: dict) -> str:
    out = []
    for i in v["ideas"]:
        out.append(f"{i['idea'].replace('_', ' ')}\n{wrap(commands.in_words(i['idea']), 2)}")
        known = IDEAS[i["idea"]].params
        rows = [
            (
                "    " + (f"{k}={p['default']:g}" if p.get("default") is not None else f"{k}=..."),
                meaning(k, known.get(k), p["meaning"]),
            )
            for k, p in i["params"].items()
        ]
        out += [paint(f"{a:26}", "#9AA1B2") + b for a, b in rows]
        out.append("")
    out += ["Every idea also has these two:",
            *(paint(f"{f'    {k}={p.default:g}':26}", "#9AA1B2") + meaning(k, p)
              for k, p in EXIT_PARAMS.items()), ""]  # fmt: skip
    return "\n".join([*out, wrap("Test one with `ont test breakout`. Change a setting by adding "
                                 "it: `ont test breakout hold_days=40`. Try a few at once: "
                                 "`ont test breakout hold_days=10,20,40`.")])  # fmt: skip


def board(v: dict) -> str:
    if not v["ideas"]:
        return "No ideas yet. Type `ont team` to let the agents look for some."
    out = []
    for x in v["ideas"]:
        verdict = f", {VERDICTS[x['verdict']]}" if x.get("verdict") else ""
        tried = x.get("configurations") or [x.get("params") or {}]
        how = commands.settings(commands.changed(x["idea"], x.get("frozen") or tried[0]))
        out += [f"{x['title']}",
                f"  {name(x['idea'])}{f', {how},' if how else ''} on {x['dataset']}, "
                f"by {x['agent']}: "
                f"{'tested' if verdict else STATES[x['state']]}{verdict}",
                *([wrap(x["reason"], 2)] if x.get("reason") else []), ""]  # fmt: skip
    return "\n".join(out).rstrip()


def screen(v: dict) -> str:
    proof = v["evidence"]
    if proof["verdict"] == "untested":
        past = "These settings were never tested on these stocks. Test them before reading " \
               "anything into a match."  # fmt: skip
    else:
        past = {
            "positive_in_backtest": "In the past test this idea beat luck. It can still fail.",
            "no_reliable_edge": "In the past test this idea could not be told apart from luck.",
            "negative_in_backtest": "In the past test this idea did worse than holding the "
            "stocks, and bad luck alone does not explain it.",
        }.get(proof["verdict"], f"Too few past trades to judge this idea. {proof['meaning']}")
    head = f"{name(v['idea']).capitalize()}, prices up to {day(v['data_through']).strip()}" + (
        ", made-up prices" if v["synthetic"] else "")  # fmt: skip
    out = [head, wrap(past), *([wrap(v["freshness"])] if v["sessions_behind"] else []), ""]
    if not v["matches"]:
        return "\n".join([*out, "No stock matches on the newest day."])
    out.append(table(["Stock", "Last price", "Note"], [
        [m["symbol"], "" if m["last_close_usd"] is None else f"{m['last_close_usd']:,.2f}",
         "fits the idea" if m["passes_risk_filters"] else m["why_not"]] for m in v["matches"]],
        "lr"))  # fmt: skip
    return "\n".join([*out, "", "A match is something to look into, not a recommendation."])


def help() -> str:
    out, front = [], "ont "
    groups = commands.help_text(False)
    wide = max(len(a) for _, rows in groups for a, _ in rows) + 3
    for group, rows in groups:
        out.append(paint(group, "#FFFFFF"))
        room = max(20, width() - wide - len(front) - 2)
        for a, b in rows:
            first, *more = textwrap.wrap(b, room)
            out.append(f"  {front + a:{wide + len(front)}}{first}")
            out += [" " * (wide + len(front) + 2) + x for x in more]
        out.append("")
    return "\n".join(out).rstrip()


def nobody(states: dict[str, tuple[str, str]]) -> str:
    """Nobody can answer: what is missing for each agent, and what to do now."""
    here_ = {a: s for a, s in states.items() if s[0] != "missing"}
    missing = [a for a in states if a not in here_]
    if len(states) == 1:
        out = [wrap(f"{all_agents.NAMES[next(iter(states))]} is not ready, so nobody can answer. "
                    "`ont use any` lets any AI that is ready answer.")]  # fmt: skip
    else:
        out = [wrap("Nobody can answer yet. ont asks the AI you already pay for, and none is ready "
                    "on this computer.")]  # fmt: skip
    out.append("")
    for a, (state, why) in sorted(here_.items(), key=lambda s: s[1][0] != "signed out"):
        who = all_agents.NAMES[a]
        if state == "signed out":
            out += [f"{who} is here, but not signed in:", f"    {all_agents.SIGN_IN[a]}", ""]
        else:
            out += [wrap(f"{who}: {why}"), ""]
    if missing:
        out.append("Or get one that is not here yet:" if here_ else "Any one of these is enough:")
        wide = max(len(all_agents.NAMES[a]) for a in missing) + 2
        out += [f"    {all_agents.NAMES[a]:{wide}}{all_agents.GET[a]}" for a in missing] + [""]
    out += [wrap("Type that in another terminal window and sign in. Then come back and ask again."),
            wrap("Without an AI, `ont demo`, `ont test`, `ont trades` and `ont history` still "
                 "work.")]  # fmt: skip
    return "\n".join(out)
