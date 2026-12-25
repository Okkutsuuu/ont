"""Every command, in one list: the menu that opens on /, the help, and what a typed line means.

A line in the box is a command, or a sentence for the assistant. `read` decides which, and fixes
what people write most: another word for the same thing, a slash, `ont` in front, an idea's name
with spaces in it. `near` finds the command somebody meant.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Sequence
from dataclasses import dataclass

from agent import agents, choice, talk
from engine.ideas import EXIT_PARAMS, IDEAS
from paper import trades

ALONE = "alone"  # typed without anything after it
SOME = "some"  # it can take more, and works without
MUST = "must"  # it needs more


@dataclass(frozen=True)
class Command:
    name: str
    what: str
    group: str
    takes: str = ALONE
    example: str = ""  # what follows the name, for the help
    also: tuple[str, ...] = ()  # other words for it
    abroad: tuple[str, ...] = ()  # the word in other languages; the menu does not list these


TESTING, STOCKS, AGENTS, PAPER, TALK = (
    "Try ideas on past prices", "Look at stocks", "Let agents work", "Practise with pretend money",
    "This program")  # fmt: skip
COMMANDS = (
    Command("test", "try an idea on past prices", TESTING, SOME, "breakout",
            abroad=("probar", "essayer", "tester", "testen")),
    Command("ideas", "the ideas you can test, and their settings", TESTING),
    Command("trades", "every win and loss of a test", TESTING, SOME, "breakout",
            ("wins", "losses")),
    Command("runs", "every test so far, side by side", TESTING, also=("tests", "compare")),
    Command("screen", "stocks that match an idea right now", TESTING, MUST, "breakout",
            ("matches",)),
    Command("history", "what a stock did, year by year", STOCKS, MUST, "TSLA",
            abroad=("historial", "historique")),
    Command("stocks", "download real prices, so you can test on them", STOCKS, MUST, "AAPL MSFT",
            ("download",)),
    Command("key", "save your free Twelve Data key, for real prices", STOCKS, also=("keys",)),
    Command("data", "the prices on this computer", STOCKS, also=("prices",)),
    Command("demo", "try everything on made-up prices", STOCKS),
    Command("agents", "pick who answers, see what is left of your plan", AGENTS, SOME, "",
            ("agent", "model", "models", "effort", "usage", "use", "status", "cost", "config",
             "settings", "login")),
    Command("team", "agents look for ideas, one of them tests", AGENTS, SOME),
    Command("watch", "see the agents at work and write to them", AGENTS,
            also=("running", "jobs")),
    Command("stop", "stop the agents that are working", AGENTS, SOME),
    Command("board", "the ideas agents had, and what became of them", AGENTS),
    Command("blind", "agents guess on old charts, with the stock names hidden", AGENTS, SOME),
    Command("account", "connect your free Alpaca paper account", PAPER, also=("connect",)),
    Command("paper", "your paper trades, won, lost and open", PAPER,
            also=("portfolio", "positions", "orders")),
    Command("buy", "write down a paper trade; you say yes or no", PAPER, MUST,
            "5 AAPL", abroad=("comprar", "compra", "acheter", "kaufen")),
    Command("sell", "sell a paper trade, or call off its order", PAPER, SOME, "AAPL",
            ("cancel",), ("vender", "vendre", "verkaufen")),
    Command("confirm", "say yes or no to the trade that waits", PAPER),
    Command("new", "start a new conversation", TALK, also=("clear", "reset")),
    Command("resume", "go on with an earlier conversation", TALK, also=("continue",)),
    Command("home", "back to the first screen", TALK),
    Command("copy", "copy the last answer, or what this screen says", TALK),
    Command("help", "this list", TALK, also=("?", "h", "commands", "man"),
            abroad=("ayuda", "ajuda", "aide", "hilfe")),
    Command("quit", "leave", TALK, also=("exit", "q", ":q", "bye", "close"),
            abroad=("salir", "sair", "quitter", "sortir", "beenden")),
)  # fmt: skip
SHELL = ("ask", "tell", "update", "decline", "check", "serve", "tools", "call", "use")
OPENS = ("watch", "resume", "new", "home")  # in a normal terminal these open the full screen
ONLY_HERE = (
    "new",
    "resume",
    "home",
    "copy",
    "quit",
    "help",
)  # not in the list for a normal terminal
BY_NAME = {c.name: c for c in COMMANDS}
OTHER = {word: c.name for c in COMMANDS for word in (*c.also, *c.abroad)}
SAYS = {  # what the menu says about a word that does one part of its command
    "model": "which model answers", "effort": "how hard it thinks",
    "usage": "what is left of your plan",
}  # fmt: skip
PICKING = ("agents", *BY_NAME["agents"].also)
BACK = ("back", "b", "atras", "volver")

IN_WORDS = {
    "momentum": "Buy a stock that went up a lot in the last months.",
    "moving_average_cross": "Buy when a stock's recent average price climbs over its long one.",
    "breakout": "Buy a stock that closes higher than it has in months.",
    "dip_in_uptrend": "Buy a sharp drop in a stock that was going up.",
    "insider_buying": "Buy after people who run the company bought its stock themselves.",
    "public_signal": "Buy when a public number about a stock, such as page views, moves oddly.",
    "earnings_move": "Buy after the market liked, or disliked, a company's results a lot.",
    "drop_without_news": "Buy a sharp drop when the company has not reported results.",
}


MEANS = {  # plainer than the engine says it
    "lookback_days": "how many trading days it looks back",
    "min_return": "how much it must have gone up: 0.2 is 20%",
    "fast_days": "days in the short average",
    "slow_days": "days in the long average",
    "drop_days": "how many days the drop may take",
    "min_drop": "how big the drop must be: 0.05 is 5%",
    "trend_days": "days in the average that it has to be above",
    "hold_days": "trading days to hold it before selling",
    "stop_pct": "sell earlier when it closes this far down: 0.1 is 10%",
    "window_days": "they must all have bought within this many days",
    "cooldown_days": "days to wait before buying the same stock again",
    "min_buyers": "how many different people must have bought",
    "min_value_usd": "how many dollars they bought for together",
    "series": "which number to watch",
    "lookback": "how many earlier values count as normal",
    "min_move": "how unusual it must be: 2 is rare, 3 is very rare",
    "yearly": "1: compare with the same time last year",
}


HOW = {  # what somebody can type, for "help test" and its like
    "test": (("test breakout", "with its usual settings"),
             ("test breakout hold_days=40", "with a setting of your own"),
             ("test breakout hold_days=10,20,40", "each of the three; the best one is kept"),
             ("ideas", "all ideas and their settings")),
    "trades": (("trades", "of the newest test"), ("trades breakout", "of one idea"),
               ("trades 2", "of the second test in the list that runs shows")),
    "screen": (("screen breakout", "the stocks that match on the newest day"),),
    "history": (("history TSLA", "one stock"), ("history tesla ford", "two next to each other")),
    "stocks": (("stocks AAPL MSFT KO", "their prices since 2012"),
               ("stocks AAPL MSFT KO --insiders", "and who in the company bought its stock")),
    "agents": (("agents", "pick from a list"), ("agents claude opus high", "or say it at once"),
               ("agents any", "whichever is ready")),
    "team": (("team", "on your newest prices"), ("stop", "stops them"),
             ("board", "every idea they had")),
    "stop": (("stop", "pick which one"), ("stop prices", "only that agent"),
             ("stop all", "all of them")),
    "buy": (("buy 5 AAPL", "five shares"), ("buy $300 of KO", "by the amount"),
            ("buy 5 AAPL and sell at 20% profit or 10% loss", "with a rule for the exit")),
    "sell": (("sell AAPL", "all of it, now"),
             ("sell AAPL at 20% profit or 10% loss", "later, by a rule")),
}  # fmt: skip


EVERYONE = ("it", "that", "them", "everything", "all", "team", "everyone")  # "stop all"


SHARES = ("stop_pct", "min_return", "min_drop")  # 0.1 in the engine, 10% for people


def limits(name: str, param) -> str:
    """From where to where a setting goes."""
    if getattr(param, "low", None) is None:
        return ""
    low, high = (f"{x:.0%}" if name in SHARES else f"{x:,g}" for x in (param.low, param.high))
    return f"{low} to {high}"


def in_words(idea: str) -> str:
    """An idea in one plain sentence."""
    return IN_WORDS.get(idea) or IDEAS[idea].summary.split(" (")[0].rstrip(".") + "."


def idea_name(words: Sequence[str]) -> tuple[str | None, list[str]]:
    """The idea that a line starts with, also when its name is written with spaces, and the rest."""
    for n in range(min(4, len(words)), 0, -1):
        name = "_".join(words[:n]).lower().replace("-", "_")
        if name in IDEAS:
            return name, list(words[n:])
    return None, list(words)


def one_stock(words: Sequence[str]) -> str | None:
    """The stock in "my NVDA order" or "tesla"; None when there is none or more than one."""
    left = [w for w in words if w.lower() not in ABOUT_A_TRADE]
    return ticker(left[0]) if len(left) == 1 and _names_stock(left[0]) else None


ABOUT_A_TRADE = set("my the all of order orders shares share stock position trade purchase".split())


def near(word: str, among: Sequence[str] = (), least: float = 0.7) -> str | None:
    """What somebody most likely meant."""
    known = list(among) or [*BY_NAME, *OTHER]
    found = difflib.get_close_matches(word.lower(), known, 1, least)
    return found[0] if found else None


def is_stock(word: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{1,5}([.-][A-Z])?", word))


BUY = re.compile(
    r"buy (?:me )?(?:(?P<shares>\d+)(?: shares?)?|\$(?P<usd>[\d,]+(?:\.\d+)?)(?: worth)?)(?: of)? "
    r"\$?(?P<stock>[a-z]+(?:[.-][a-z]+)?)(?: stock| shares?)?(?P<rest>(?:[ ,;.].*)?)",
    re.I)  # fmt: skip
SELL = re.compile(r"sell (?:my |the |all )*\$?(?P<stock>[a-z]+(?:[.-][a-z]+)?)(?: shares| stock)?"
                  r"(?P<rest>[ ,](?:at|when|if|with)\b.*\d.*)", re.I)  # fmt: skip
UP = {"profit", "profits", "gain", "gains", "up", "target", "rises", "win"}
DOWN = {"loss", "stop", "down", "drops", "falls", "loses", "lose", "stoploss"}
LONG_NAMES = {  # of more than one word
    "coca cola": "KO", "general motors": "GM", "home depot": "HD", "bank of america": "BAC",
    "jp morgan": "JPM", "berkshire hathaway": "BRK.B", "procter and gamble": "PG",
    "general electric": "GE", "american express": "AXP", "goldman sachs": "GS",
    "morgan stanley": "MS", "wells fargo": "WFC", "exxon mobil": "XOM", "eli lilly": "LLY",
    "johnson and johnson": "JNJ", "johnson & johnson": "JNJ", "best buy": "BBY",
}  # fmt: skip
COMPANIES = {  # how people call them
    "tesla": "TSLA", "apple": "AAPL", "microsoft": "MSFT", "nvidia": "NVDA", "amazon": "AMZN",
    "google": "GOOGL", "alphabet": "GOOGL", "meta": "META", "facebook": "META", "netflix": "NFLX",
    "ford": "F", "coca-cola": "KO", "cocacola": "KO", "coke": "KO", "pepsi": "PEP",
    "disney": "DIS", "walmart": "WMT", "fedex": "FDX", "nike": "NKE", "intel": "INTC",
    "boeing": "BA", "starbucks": "SBUX", "mcdonalds": "MCD", "costco": "COST", "visa": "V",
    "mastercard": "MA", "palantir": "PLTR", "uber": "UBER", "airbnb": "ABNB", "spotify": "SPOT",
    "target": "TGT", "adobe": "ADBE", "oracle": "ORCL", "salesforce": "CRM", "paypal": "PYPL",
    "coinbase": "COIN", "berkshire": "BRK.B", "exxon": "XOM", "pfizer": "PFE", "toyota": "TM",
}  # fmt: skip
WELL_KNOWN = (("TSLA", "Tesla"), ("AAPL", "Apple"), ("MSFT", "Microsoft"), ("NVDA", "Nvidia"),
              ("AMZN", "Amazon"), ("GOOGL", "Google"), ("KO", "Coca-Cola"), ("F", "Ford"),
              ("SPY", "the whole market in one fund"))  # fmt: skip


def ticker(word: str) -> str:
    """A stock the way it is traded: TSLA for tesla."""
    return COMPANIES.get(word.lower().strip("$'\".,?!"), word.strip("$'\",?!").upper())


def named_short(text: str) -> str:
    """The same line with KO for "coca cola"."""
    return re.sub(rf"\b({'|'.join(map(re.escape, LONG_NAMES))})\b",
                  lambda m: LONG_NAMES[m[1].lower()], text, flags=re.I)  # fmt: skip


def meant(stock: str) -> str:
    """The well-known ticker that a wrong one is close to, or nothing."""
    known = [t for t in dict.fromkeys(COMPANIES.values()) if len(t) > 2]
    close = [t for t in known if sorted(t) == sorted(stock.upper())]
    for some in ([t for t, _ in WELL_KNOWN if len(t) > 2], known):
        close += difflib.get_close_matches(stock.upper(), some, 1, 0.74)
    return close[0] if close and close[0] != stock.upper() else ""


NOT_STOCKS = set("it that them some worth of the stock stocks now more low high a an".split())
FILLER = set(
    "on in my the paper account please then with a an sell sells exit it its it's is at when "
    "if once of or by to take for me".split()
)


def purchase(text: str) -> dict | None:
    """What "buy 5 shares of AAPL on paper and sell at 20% profit" asks for. None when any of it is
    not understood: then it is a sentence for the assistant, and never a guess."""
    text = named_short(" ".join(text.split()))
    if text.lower().split(" ")[0] in ("comprar", "compra", "acheter", "kaufen"):
        text = "buy " + text.partition(" ")[2]
    text = re.sub(r"\b(acci[oó]n(es)?|actions?|aktien?)( de| von)?\b", "shares", text, flags=re.I)
    if (m := re.match(r"buy \$?([a-z.-]+) (\d+)(?: shares?)?(?= |$)", text, re.I)) and m[
        1
    ].lower() != "me":  # buy AAPL 100
        text = f"buy {m[2]} {m[1]}{text[m.end() :]}"
    if only := re.fullmatch(r"buy \$?([a-z]+(?:[.-][a-z]+)?)", text, re.I):  # how many?
        return dict(stock=ticker(only[1])) if _names_stock(only[1]) else None
    m = BUY.fullmatch(text)
    if not m or not _names_stock(m["stock"]):
        return None
    rules, words = exit_rules(m["rest"]), set(m["rest"].lower().split())
    if words & {"when", "if", "once"} and not words & {"sell", "sells", "exit"}:
        return None  # "buy 5 AAPL when it drops 10%" is about the price it is bought at
    return None if rules is None else rules | dict(
        stock=ticker(m["stock"]), shares=int(m["shares"]) if m["shares"] else None,
        usd_amount=float(m["usd"].replace(",", "")) if m["usd"] else None)  # fmt: skip


def no_stock(text: str) -> bool:
    """ "buy 5" or "buy $100 of": it is a purchase, and the stock is still missing."""
    return bool(re.fullmatch(r"\w+(?: me)? \$?\d[\d,.]*(?: shares?| stocks?)?(?: of)?", text, re.I))


def _names_stock(word: str) -> bool:
    return word.lower() not in NOT_STOCKS and is_stock(ticker(word))


def new_rules(text: str) -> tuple[str, dict] | None:
    """What "sell AAPL at 20% profit or 10% loss" asks for: the stock, and when to sell it."""
    m = SELL.fullmatch(" ".join(text.split()))
    rules = exit_rules(m["rest"]) if m and _names_stock(m["stock"]) else None
    return (ticker(m["stock"]), rules) if rules else None


def some_of(text: str) -> str:
    """The stock in "sell 1 share of NVDA": only all of a paper trade can be sold."""
    m = re.fullmatch(r"sell \d+(?: shares?)?(?: of)?(?: my)? \$?([a-z.-]+)(?: shares?)?",
                     named_short(" ".join(text.split())), re.I)  # fmt: skip
    return ticker(m[1]) if m and _names_stock(m[1]) else ""


def exit_rules(text: str) -> dict | None:
    """ "sell at 20% profit or 10% loss" as numbers. None when a word of it is not understood."""
    out = {}
    for part in re.split(r"[,;]| and | but | or ", text.lower().rstrip(". ")):
        number = re.search(r"(\d+(?:\.\d+)?) ?(?:%|percent)", part)
        words = set(re.sub(r"(\d+(?:\.\d+)?) ?(?:%|percent)", " ", part, count=1).split())
        if words - UP - DOWN - FILLER or bool(number) != bool(words & (UP | DOWN)) or (
                words & UP and words & DOWN):  # fmt: skip
            return None
        if number:
            name = "take_profit_pct" if words & UP else "stop_loss_pct"
            if name in out:
                return None
            out[name] = float(number[1])
    return out


def secret(text: str) -> bool:
    """Whether a line has something in it that looks like a key: it is never sent or kept."""
    return any(re.search("[0-9]", w) and re.search("[A-Za-z]", w) for w in
               re.findall(r"\b[A-Za-z0-9]{18,}\b", text)) or "sk-" in text and bool(
        re.search(r"\bsk-[\w-]{16,}", text))  # fmt: skip


def elsewhere(text: str) -> bool:
    """Whether a line belongs in a normal terminal, such as the one that signs an agent in."""
    text = " ".join(text.split())
    return text in (*agents.SIGN_IN.values(), *agents.GET.values()) or bool(
        re.match(r"(curl|npm|npx|brew|sudo|git|pip|uv|cd|export) \S", text)
        and re.search(r"[-/|=.~]", text))  # fmt: skip


def said_inside(text: str) -> str:
    """An agent's words with the commands as they are typed in here: account, not ont account."""
    names = "|".join((*BY_NAME, *SHELL))
    return re.sub(rf"\bont ({names})\b", r"\1", text)


@dataclass(frozen=True)
class Line:
    """What a typed line is: a command with its words, or a sentence (`name` is None)."""

    name: str | None
    rest: tuple[str, ...] = ()
    typed: str = ""  # the first word as it was written
    hint: str = ""  # a command that was probably meant


def read(words: Sequence[str], forced: bool = False) -> Line:
    """`forced`: it began with a slash, so it can only be a command."""
    line = " ".join(words)
    if said := PHRASES.get(line.lower().strip(" .!?")):
        return Line(said, (), said)
    if not forced and (said := _asked_for(line)):
        return said
    words = named_short(line).split() if named_short(line) != line else list(words)
    if len(words) > 2 and words[:2] in (["look", "up"], ["Look", "up"]):
        words = ["history", *words[2:]]
    if len(words) > 1 and words[0].lower() in ("ont", "ontivum"):
        words, forced = words[1:], True
    if not words:
        return Line(None)
    first, rest = words[0].lower(), words[1:]
    name = OTHER.get(first, first)
    if name in SMALL:  # history of tesla, trades of the momentum idea
        rest = [w for w in rest if w.lower() not in SMALL[name]] or rest
    if first == "compare" and len(rest) > 1 and _goes_with("history", first, rest):
        name = "history"
    if first in BACK and not rest:
        return Line("back", (), first)
    if first in ("--help", "-h"):
        return Line("help", (), first)
    if rest and name != "buy" and re.match(r"\$?\d", rest[0]) and near(first, ("buy",), 0.6) \
            and purchase(" ".join(["buy", *rest])):  # fmt: skip
        return Line(None, (), first, "buy")
    if len(words) == 2 and rest[0].lower() in ("test", "history") and name not in BY_NAME:
        last = rest[0].lower()  # breakout test, tesla history
        if last == "history" and _names_stock(first) and (words[0].isupper() or first in COMPANIES):
            return Line("history", (words[0],), last)
        if last == "test" and near(first, [w for i in IDEAS for w in i.split("_")[:1]]):
            return Line("test", (words[0],), last)
    if name in BY_NAME or name in SHELL:
        if forced or not rest or _goes_with(name, first, rest):
            return Line(name, tuple(rest), first)
        return Line(None, (), first)
    if forced:
        return Line(None, (), first, near(first) or "")
    if len(words) == 1 and len(first) > 2 and not is_stock(words[0]) \
            and (hint := near(first, (), 0.78 if len(first) < 4 else 0.74)):  # fmt: skip
        return Line(None, (), first, hint)
    if picked := _picks(words):
        return Line("agents", tuple(picked), "use")
    if rest and (hint := near(first, ("test", "trades", "history", "screen", "sell"), 0.74)) \
            and _goes_with(hint, hint, rest):  # fmt: skip
        return Line(None, (), first, hint)
    return Line(None, (), first)


POLITE = re.compile(
    r"^(?:(?:ok|okay|yes|yeah|sure|hi|hey|please|now|then|so|and|just|let'?s|let us|(?:can|could|"
    r"will|would) (?:you|we|i)|i(?: want|'d like| would like|'ll| will)(?: to)?|we|do|run|start|"
    r"open|show me|give me|take me to|go to|the|a|an)[ ,]+)+", re.I)  # fmt: skip
AFTER = re.compile(r"(?:[ ,]+(?:please|now|for me|thanks|thank you|thing|page|screen|again))+$",
                   re.I)  # fmt: skip
PLAIN = ("demo", "test", "trades", "runs", "ideas", "history", "paper", "account", "help", "home",
         "team", "board", "agents", "back", "quit", "new", "buy", "sell", "key", "data",
         "stop")  # fmt: skip


def _asked_for(line: str) -> Line | None:
    """ "ok, show me the demo please" is the command demo. Only when nothing else is left of the
    sentence: anything more is a question. A purchase still gets its own question."""
    short = AFTER.sub("", POLITE.sub("", line.strip(" .!?"))).strip(" .!?")
    if not short or short == line.strip(" .!?"):
        return None
    if short.lower() in COMPANIES or short.lower() in LONG_NAMES:  # show me tesla
        return Line("history", (ticker(named_short(short)),), "history")
    got = read(short.split())
    return got if got.name in PLAIN and (got.rest or got.typed in (got.name, short.lower())
                                         or short.lower() in PHRASES) else None  # fmt: skip


SMALL = {  # words between a command and what it is about, which change nothing
    "history": "of for the and please price stock with to over years".split(),
    "trades": "of for from the idea test please".split(),
    "test": "on for the idea please".split(), "screen": "on for the idea please".split(),
}  # fmt: skip
SMALL["runs"] = SMALL["history"]  # compare tesla and ford
PHRASES = {  # what the first screen says about each command, for who types that
    "try it on made up prices": "demo", "made up prices": "demo", "made-up prices": "demo",
    "try it on made-up prices": "demo", "look up what a stock did": "history",
    "get real prices": "stocks", "practise with pretend money": "paper",
    "practice with pretend money": "paper", "practise trading": "paper",
    "practice trading": "paper", "help me": "help", "au revoir": "quit", "adios": "quit",
    "pick the ai that answers": "agents",
    "see everything it can do": "help", "try an idea on past prices": "test",
    "see every win and loss": "trades", "agents look for ideas": "team",
    "pick who answers": "agents", "start over": "new", "new conversation": "new",
    "sign in": "agents", "log in": "agents", "login": "agents", "go back": "back",
    "go home": "home", "shortcuts": "help", "goodbye": "quit", "good bye": "quit",
}  # fmt: skip


def _picks(words: list[str]) -> list[str]:
    """ "claude opus high" or "switch to codex": the agent, model and effort that it names."""
    if len(words) > 2 and words[0].lower() in ("switch", "change") and words[1].lower() == "to":
        words = words[2:]
    elif len(words) < 2:
        return []
    known = words[0].lower() in agents.NAMES and len(words) < 4
    return words if known and all(choice.names(w) for w in words) else []


def _goes_with(name: str, first: str, rest: list[str]) -> bool:
    """Whether these words can follow a command. "test breakout" is one, "test whether insiders beat
    the market" is a question."""
    if rest[0].startswith("-"):
        return True
    if name in ("test", "screen"):
        idea, more = idea_name(rest)
        return len(rest) == 1 or idea is not None and (
            all("=" in w or w[0] == "-" or idea_name([w])[0] for w in more)
            or len(more) == 1 and (is_stock(more[0].upper()) or more[0].lower() in COMPANIES)
            or more[0][0] == "-")  # fmt: skip
    if name == "trades":
        idea, more = idea_name(rest)
        return len(rest) == 1 or (idea is not None and (not more or more[0].startswith("-")))
    if name == "history":
        return all(_names_stock(w) for w in rest) and (
            len(rest) == 1 or all(w.isupper() or w.lower() in COMPANIES for w in rest))  # fmt: skip
    if name == "account":
        return all(w.lower() in ("my", "alpaca", "paper", "account", "the", "to", "practice",
                                 "practise", "a") for w in rest)  # fmt: skip
    if name == "help":
        return len(rest) == 1
    if name == "resume":
        return len(rest) == 1 and rest[0].isdigit()
    if name == "runs":
        return all(w.isdigit() for w in rest)
    if name == "buy":
        line = " ".join([first, *rest])
        return purchase(line) is not None or no_stock(line)
    if name == "sell":
        line = " ".join(["sell", *rest])
        return bool(one_stock(rest) or new_rules(line) or some_of(line))
    if name == "stop":
        return len(rest) == 1
    if name == "stocks":
        names = [w for w in rest if not w.startswith("-")]
        return bool(names) and all(w.isupper() or w.lower() in COMPANIES for w in names[1:]) \
            and (names[-1].isupper() or names[-1].lower() in COMPANIES)  # fmt: skip
    if name == "agents":
        return (
            len(rest) <= 3
            and all(re.fullmatch(r"[\w.:-]+", w) for w in rest)
            and (
                first != "use"
                and len(rest) == 1
                or rest[0].lower() in ("claude", "codex", "grok", "any")
                or first in ("use", "model", "effort")
                and len(rest) <= 2
            )
        )
    if name == "tell":
        return rest[0].startswith("@") and len(rest) > 1
    return name in ("call", "ask", "serve")


# --- the menu ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Choice:
    """One row of the menu: what it puts in the box, what it shows, and whether enter runs it."""

    value: str
    shown: str
    what: str
    runs: bool = True


def menu(text: str, ws=None) -> list[Choice]:
    """What fits what is typed so far, best first. Only a line that begins with / opens it."""
    if not text.startswith("/"):
        return []
    first, space, rest = text[1:].partition(" ")
    if not space:
        return _commands(first.lower())
    name = OTHER.get(first.lower(), first.lower())
    if " " in rest.strip():
        return []
    word = rest.strip().lower()
    rows = [c for c in _more(name, first.lower(), ws) if word in c[0].lower()]
    rows = [r for r in rows if r[0].lower() != word]
    return [Choice(f"/{first} {value}", value, what) for value, what in rows]


FIRST = ("test", "trades", "history", "buy", "paper", "team", "agents", "resume", "help", "quit")


def _commands(word: str) -> list[Choice]:
    def row(c: Command, shown: str = "") -> Choice:
        name = shown or c.name
        return Choice(f"/{name}", f"/{name}", SAYS.get(name, c.what), c.takes != MUST)

    if not word:  # what people want most comes first
        rest = [n for n in BY_NAME if n not in FIRST]
        return [row(BY_NAME[OTHER.get(n, n)], n) for n in (*FIRST, *rest, *SAYS)]
    starts = [row(c) for c in COMMANDS if c.name.startswith(word)]
    names = {r.value for r in starts}
    others = []
    for c in COMMANDS:  # one word for each command, unless the words do different things
        fits = [o for o in c.also if len(o) > 2 and o.startswith(word)]
        if fits and f"/{c.name}" not in names:
            others += [row(c, o) for o in fits if o == fits[0] or o in SAYS and fits[0] not in SAYS]
    inside = [row(c) for c in COMMANDS if len(word) > 2 and (word in c.name or word in c.what)
              and f"/{c.name}" not in names]  # fmt: skip
    found = starts + others + [r for r in inside if r.what not in {o.what for o in others}]
    if not found and len(word) > 2 and (meant := near(word)):  # /modle
        found = [row(BY_NAME[OTHER.get(meant, meant)], meant)]
    return found


def _more(name: str, first: str, ws) -> list[tuple[str, str]]:
    if name in ("test", "screen"):
        return [(i, in_words(i)) for i in IDEAS]
    if ws is None:
        return []
    if name == "trades":
        done = {}
        for r in ws.runs():
            done.setdefault(r["idea"], f"tested on {r['dataset']}")
        return list(done.items())
    if name == "agents":
        return _who(first)
    if name == "buy":
        return [(f"1 {s}", what) for s, what in WELL_KNOWN]
    if name == "history":
        real = [d for d in ws.datasets() if not d["synthetic"]]
        mine = [(s, f"in {d['dataset']}") for d in real for s in d["symbols"]]
        return list({s: what for s, what in [*WELL_KNOWN, *mine]}.items())
    if name == "stop" and (going := talk.going_on(ws)):
        return [(a["name"], "stops after the step it is on")
                for a in talk.follow(ws, going[0]["run"])["agents"] if not a["ended"]]  # fmt: skip
    if name == "sell":
        return [(t["stock"], "ordered, not bought yet" if t["result"] == "waiting" else
                 f"{t['shares']:g} shares") for t in trades.trades(ws)
                if t["result"] in ("open", "waiting")]  # fmt: skip
    return []


EFFORTS = {"low": "quick answers, uses the least", "medium": "in between",
           "high": "thinks longer", "xhigh": "thinks much longer",
           "max": "the longest, uses the most"}  # fmt: skip


def _who(first: str) -> list[tuple[str, str]]:
    """What can follow agents, model and effort, without asking the agents, which takes a while."""
    if first == "effort":
        return list(EFFORTS.items())
    if first in ("model", "models"):
        return [(m, "Claude, the newest of its kind") for m in choice.CLAUDE_MODELS]
    return [("any", "whichever is ready"), *((a, "") for a in agents.NAMES)]


def help_text(inside: bool, width: int = 96) -> list[tuple[str, list[tuple[str, str]]]]:
    """The commands by group: (group, [(how to write it, what it does)])."""
    out = []
    for group in (TESTING, STOCKS, AGENTS, PAPER, TALK):
        rows = [(f"{c.name} {c.example}".strip(), c.what) for c in COMMANDS if c.group == group
                and (inside or c.name not in ONLY_HERE)]  # fmt: skip
        if group == AGENTS and not inside:
            rows += [("use claude opus high", "pick who answers, with a model and an effort"),
                     ("tell @prices faster", "write to an agent while it works")]  # fmt: skip
        if group == PAPER and not inside:
            rows += [("decline", "throw away the trade that waits")]
        if group == TALK and not inside:
            rows += [('ask "is Tesla cheap?"', "one question, answered right here"),
                     ("--continue", "open it and go on with the last conversation"),
                     ("--resume", "open it and pick an earlier conversation"),
                     ("update", "get the newest version")]  # fmt: skip
        out.append((group, rows))
    return out


def settings(params: dict) -> str:
    """The settings of a test the way a person would say them."""
    say = {
        "hold_days": "holds {} days", "stop_pct": "sells if down {:.0%}",
        "lookback_days": "looks back {} days", "min_return": "up at least {:.0%}",
        "fast_days": "short average {} days", "slow_days": "long average {} days",
        "drop_days": "drop within {} days", "min_drop": "drop of at least {:.0%}",
        "trend_days": "trend over {} days", "min_buyers": "at least {} buyers",
        "window_days": "within {} days", "min_value_usd": "worth ${:,.0f} or more",
        "cooldown_days": "buys the same stock again after {} days at the soonest",
    }  # fmt: skip
    return ", ".join(say[k].format(v) if k in say else f"{k.replace('_', ' ')} {v}"
                     for k, v in params.items())  # fmt: skip


def changed(idea: str, params: dict) -> dict:
    """Only the settings that are not the usual ones."""
    usual = (IDEAS[idea].params if idea in IDEAS else {}) | EXIT_PARAMS
    return {k: v for k, v in params.items() if k not in usual or usual[k].default != v}
