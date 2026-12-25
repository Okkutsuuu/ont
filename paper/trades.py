"""Tickets, the person's yes, exit rules, and what became of every paper trade.

    prepare_*        an agent writes a ticket: what would happen, in plain words. Nothing is sent
    confirm          only the person's own yes (ontivum, or python -m paper confirm) sends it
    sync             asks Alpaca what filled and puts back any exit rule that is missing
    trades           every trade with its win or loss, read from disk

A sell-at-profit or stop rule is an order that waits at Alpaca, so it works while this computer is
off. Alpaca has no "sell by this date" order: that rule is carried out by sync, so only while
Ontivum is open. Alpaca also drops waiting orders after 90 days; sync renews them before that.

<home>/paper.jsonl keeps every ticket and every change, append-only. What was bought and sold always
comes from Alpaca's own orders, never from what this file expected to happen.
"""

from __future__ import annotations

import contextlib
import functools
import math
import uuid
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal

from agent.workspace import Workspace, WorkspaceError, append_line, read_lines
from engine.calendar import ET, nyse
from paper.broker import NotSure, PaperAccount, PaperError, Refused

try:
    import fcntl
except ImportError:  # Windows: one Ontivum at a time
    fcntl = None

NOTE = (
    "Not financial advice, and we are not financial professionals. This is pretend money on "
    "Alpaca's paper account; with real money you could lose it. You decide, at your own risk."
)
MARKET = "SPY"  # every trade is shown next to simply holding this
TICKET_LIFE = timedelta(minutes=15)
OVER_LAST = 0.01  # a purchase may cost this much more than the last price, unless told otherwise
RENEW = timedelta(days=14)
LOST_AFTER = timedelta(minutes=3)
IN_ONE_STOCK = 0.24  # the engine's own limit, used here as a warning
OVER = {"filled", "canceled", "expired", "rejected", "replaced"}  # any other status still counts
# an answer of another shape than Alpaca's own
UNREADABLE = (KeyError, IndexError, TypeError, ValueError, AttributeError)
WHY = {"sale": "you sold it", "due": "its sell-by date came",
       "late": "it was already past your stop"}  # fmt: skip


def _now() -> datetime:
    return datetime.now(UTC)


def _said(fn):
    """The command line and the screens get a sentence instead of a crash."""

    @functools.wraps(fn)
    def run(*args, **kwargs) -> dict:
        try:
            return fn(*args, **kwargs)
        except (PaperError, WorkspaceError) as err:
            return dict(error=str(err))

    return run


@contextlib.contextmanager
def _alone(ws: Workspace):
    """Two programs must not repair the same exit rule at the same moment."""
    with open(ws.home / "paper.lock", "w") as f:
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


# --- the record ----------------------------------------------------------------------------------


def _write(ws: Workspace, event: str, key: str, /, **facts) -> None:
    at = _now().isoformat(timespec="seconds")
    append_line(ws.home / "paper.jsonl", dict(event=event, id=key, at=at, **facts))


def _record(ws: Workspace) -> dict[str, dict]:
    """Every ticket with its present state, oldest first: the events of the file, replayed.

    A confirmed purchase is a trade: its ticket also carries `rules`, `goal` and `seen`."""
    out: dict[str, dict] = {}
    for e in read_lines(ws.home / "paper.jsonl"):
        kind, key, at = e.pop("event"), e.pop("id"), e.pop("at")
        if kind != "prepared" and key not in out:
            continue  # its first line was lost
        if kind == "prepared":
            out[key] = dict(ticket=key, state="prepared", prepared_at=at, seen={}, **e)
        elif kind == "seen":  # what Alpaca showed
            out[key]["seen"] |= e
        elif kind == "goal":  # the person changed the exit rule or wants to sell
            out[key] |= e
        else:  # declined, sending, placed, refused, done
            out[key] |= dict(state=kind, answered_at=at, **e)
    return out


def _is_trade(t: dict) -> bool:
    return t["kind"] == "buy" and t["state"] in ("sending", "placed", "done")


def _find(ws: Workspace, trade: str) -> dict:
    """An open trade by its id or, because there is only one per stock, by its stock."""
    live = [t for t in _record(ws).values() if _is_trade(t) and t["state"] != "done"]
    for t in live:
        if trade in (t["ticket"], t["stock"]) or str(trade).upper() == t["stock"]:
            return t
    raise WorkspaceError(f"no open paper trade called {trade}")


# --- words and prices ----------------------------------------------------------------------------


def usd(x: float) -> str:
    return f"${x:,.2f}" if abs(x) >= 1 or x == 0 else f"${x:,.4f}"


def _tick(price: float, rounding=ROUND_HALF_UP) -> float:
    """Alpaca takes whole cents, or hundredths of a cent under one dollar."""
    step = Decimal("0.01") if price >= 1 else Decimal("0.0001")
    return float(Decimal(str(price)).quantize(step, rounding))


def _text(price: float) -> str:
    return f"{price:.2f}" if price >= 1 else f"{price:.4f}"


def cash(x: float) -> str:
    """An amount of money, as opposed to the price of one share: always whole cents."""
    return f"${x:,.2f}"


def _pct(x: float) -> str:
    return f"{x:g}%"


def _count(n: float) -> str:
    """Shares as Alpaca reads them: every digit, never 1e+06."""
    return f"{n:.9f}".rstrip("0").rstrip(".")


def _shares(n: float) -> str:
    return f"{_count(n)} share" + ("" if n == 1 else "s")


def _time(at: str | datetime) -> datetime:
    return at if isinstance(at, datetime) else datetime.fromisoformat(at)


def _day(d: date) -> str:
    return f"{d:%A} {d:%B} {d.day}"


def _next_close(now: datetime) -> datetime:
    """The end of this trading day, or of the next one when the market is closed."""
    cal, day = nyse(), now.astimezone(ET).date()
    if not cal.is_session(day) or now >= cal.close_at(day):
        day = cal.next_session_after(day)
    return cal.close_at(day)


def _is_open(now: datetime) -> bool:
    cal, day = nyse(), now.astimezone(ET).date()
    return cal.is_session(day) and cal.open_at(day) <= now < cal.close_at(day)


# --- exit rules ----------------------------------------------------------------------------------


def _rules(take_profit_pct: float | None, stop_loss_pct: float | None,
           sell_by: str | None) -> dict:  # fmt: skip
    def percent(x, most: float, what: str) -> float | None:
        if x is None:
            return None
        if isinstance(x, bool) or not isinstance(x, int | float) or not 1 <= x <= most:
            raise WorkspaceError(f"{what} is a percentage from 1 to {most:g}: 20 means 20%")
        return float(x)

    day = None
    if sell_by is not None:
        try:
            day = date.fromisoformat(sell_by)
        except (TypeError, ValueError):
            raise WorkspaceError("sell_by must be a date like 2027-01-29") from None
        today = _now().astimezone(ET).date()
        if not today < day <= today + timedelta(days=366):
            raise WorkspaceError("sell_by must be after today and within a year")
        if not nyse().is_session(day):
            raise WorkspaceError(f"the market is closed on {day}; pick a trading day")
    return dict(take_profit_pct=percent(take_profit_pct, 1000, "take_profit_pct"),
                stop_loss_pct=percent(stop_loss_pct, 95, "stop_loss_pct"),
                sell_by=day and day.isoformat())  # fmt: skip


def _prices(rules: dict, paid: float) -> tuple[float | None, float | None]:
    """(sell at or above, sell at or below) for a price paid."""
    up, down = rules["take_profit_pct"], rules["stop_loss_pct"]
    # the profit is rounded up, so "up 20%" is never 19.99%
    return (_tick(round(paid * (1 + up / 100), 6), ROUND_CEILING) if up else None,
            _tick(paid * (1 - down / 100)) if down else None)  # fmt: skip


def exits(rules: dict, paid: float) -> list[dict]:
    """The exit rules in plain words, each with who carries it out."""
    top, low = _prices(rules, paid)
    out = []
    if top:
        out.append(dict(says=f"Sell when it is up {_pct(rules['take_profit_pct'])}, at "
                             f"{usd(top)}.", held_by="alpaca"))  # fmt: skip
    if low:
        out.append(dict(says=f"Sell when it is down {_pct(rules['stop_loss_pct'])}, at {usd(low)}. "
                             "A sudden drop can sell for less.", held_by="alpaca"))  # fmt: skip
    if rules["sell_by"]:
        day = date.fromisoformat(rules["sell_by"])
        out.append(dict(says=f"Sell on {_day(day)} if it has not sold before.", held_by="ontivum"))
    return out


def _exit_words(rules: dict, paid: float) -> tuple[list[str], list[str]]:
    """How it sells, and what to watch out for."""
    rows = exits(rules, paid)
    if not rows:
        return ["No exit rule: it stays until you say sell."], []
    said = []
    if rules["take_profit_pct"] and not rules["stop_loss_pct"]:
        said.append("If the price falls, nothing sells it for you: there is no stop.")
    if any(r["held_by"] == "alpaca" for r in rows):
        said.append("This also works while Ontivum is closed. Open Ontivum at least every two "
                    "months, because Alpaca drops waiting orders after 90 days.")  # fmt: skip
    if rules["sell_by"]:
        said.append("Alpaca cannot sell on a date, so that only happens while Ontivum is open.")
    return [r["says"] for r in rows], said


# --- tickets: what would happen, nothing sent ----------------------------------------------------


def _ticket(ws: Workspace, kind: str, *parts: list[str], **facts) -> dict:
    """parts: what happens, how it sells, what to watch out for; each stands apart on the ticket."""
    key, until = uuid.uuid4().hex[:10], _now() + TICKET_LIFE
    says = "\n\n".join("\n".join(p) for p in (*parts, [NOTE]) if p)
    _write(ws, "prepared", key, kind=kind, says=says,
           expires_at=until.isoformat(timespec="seconds"), **facts)  # fmt: skip
    return dict(ticket=key, says=says, expires_at=until.isoformat(timespec="seconds"),
                state="waiting for the person's own yes; nothing was sent")  # fmt: skip


def _free(ws: Workspace, account: dict) -> float:
    """Cash, never borrowed money, without what purchases that still wait may need."""
    cash = float(account["cash"])
    spoken_for = [t["shares"] * t["max_price"] for t in _record(ws).values()
                  if _is_trade(t) and t["state"] != "done"
                  and not t["seen"].get("bought_shares")]  # fmt: skip
    return min(cash, float(account.get("buying_power", cash))) - sum(spoken_for)


def _check_buy(ws: Workspace, account: dict, stock: str, needs: float) -> None:
    """One trade per stock, never with borrowed money. Asked when a ticket is written and again at
    the yes, because other tickets may have been answered in between."""
    for t in _record(ws).values():
        if _is_trade(t) and t["state"] != "done" and t["stock"] == stock:
            raise WorkspaceError(
                f"You already have a paper trade in {stock}. `ont sell {stock}` sells it, and "
                f"`ont sell {stock} at 20% profit` changes when it is sold.")  # fmt: skip
    if account.get("status") != "ACTIVE" or account.get("trading_blocked"):
        raise WorkspaceError("Alpaca is not letting this paper account trade right now")
    free = _free(ws, account)
    if needs > free:
        raise WorkspaceError(f"that needs up to {usd(needs)} and the paper account has "
                             f"{usd(max(free, 0))} free")  # fmt: skip


def prepare_buy(
    ws: Workspace,
    broker: PaperAccount,
    stock: str,
    *,
    usd_amount: float | None = None,
    shares: int | None = None,
    take_profit_pct: float | None = None,
    stop_loss_pct: float | None = None,
    sell_by: str | None = None,
    max_price: float | None = None,
    why: str = "",
    backed_by: str = "",
) -> dict:
    rules = _rules(take_profit_pct, stop_loss_pct, sell_by)
    if (usd_amount is None) == (shares is None):
        raise WorkspaceError("say how much to buy: either dollars or a number of shares")
    for x, what in ((usd_amount, "dollars"), (shares, "shares"), (max_price, "max_price")):
        if x is not None and (isinstance(x, bool) or not isinstance(x, int | float)
                              or not math.isfinite(x) or x <= 0):  # fmt: skip
            raise WorkspaceError(f"{what} must be a number above zero")
    if shares is not None and shares != int(shares):
        raise WorkspaceError("whole shares only: Alpaca cannot hold an exit rule for part of one")
    asset = broker.asset(stock)
    stock = asset["symbol"]
    if asset.get("class") != "us_equity" or not asset.get("tradable"):
        raise WorkspaceError(f"{stock} cannot be traded at Alpaca")
    account = broker.account()
    _check_buy(ws, account, stock, 0)
    last, at = broker.last(stock)
    most = _tick(max_price if max_price else last * (1 + OVER_LAST))
    guess = min(last, most)
    n = int(shares) if shares is not None else int(usd_amount // most)
    if n < 1:
        raise WorkspaceError(f"one share of {stock} can cost up to {usd(most)}, more than "
                             f"{usd(usd_amount)}. Whole shares only")  # fmt: skip
    _check_buy(ws, account, stock, n * most)
    now = _now()
    until = _next_close(now)
    says = [
        f"Paper trade: buy {_shares(n)} of {stock} ({asset.get('name') or stock}) at about "
        f"{usd(guess)}, {cash(n * guess)} in all. Never above {usd(most)} a share."
    ]
    if usd_amount is not None:
        says.append(f"That is the most whole shares that {usd(usd_amount)} buys.")
    if most < last:
        says.append(f"The price is {usd(last)} now, so it only buys if that drops.")
    if not _is_open(now):
        says.append(f"The market is closed, so it waits for the open on {_day(until.date())}.")
    says.append(f"If it is not bought by the end of {_day(until.date())}, Ontivum calls it off the "
                "next time you open it. Until then it can still be bought.")  # fmt: skip
    selling, careful = _exit_words(rules, guess)
    equity = float(account["equity"])
    share = n * guess / equity if equity > 0 else 1.0
    if share > IN_ONE_STOCK:
        careful.append(f"This puts {share:.0%} of the account in one stock. The engine's own tests "
                       f"stop at {IN_ONE_STOCK:.0%}.")  # fmt: skip
    if now - _time(at) > timedelta(days=4):
        careful.append(f"The last price seen is from {_time(at):%Y-%m-%d}: this stock trades "
                       "rarely, so expect a different one.")  # fmt: skip
    if backed_by:
        careful.append(backed_by)
    return _ticket(ws, "buy", says, selling, careful, stock=stock, shares=n, max_price=most,
                   guess=guess, rules=rules, goal="hold", why=str(why)[:1000],
                   call_off_after=until.astimezone(UTC).isoformat())  # fmt: skip


def prepare_exits(
    ws: Workspace,
    trade: str,
    take_profit_pct: float | None = None,
    stop_loss_pct: float | None = None,
    sell_by: str | None = None,
) -> dict:
    """The new rules replace all the old ones."""
    t, rules = _find(ws, trade), _rules(take_profit_pct, stop_loss_pct, sell_by)
    if t["goal"] == "sell":
        raise WorkspaceError(f"{t['stock']} is already being sold")
    if not t["seen"].get("bought_shares"):
        raise WorkspaceError(f"{t['stock']} is not bought yet. Call that purchase off and make a "
                             "new one with the rule you want")  # fmt: skip
    says = [f"Paper trade: change the exit rule of {t['stock']}. It replaces the old one."]
    old = t["rules"]
    if old.get("stop_loss_pct") and not rules.get("stop_loss_pct"):
        says.append(f"That takes away its stop at {_pct(old['stop_loss_pct'])} down.")
    if old.get("take_profit_pct") and not rules.get("take_profit_pct"):
        says.append(f"That takes away its sale at {_pct(old['take_profit_pct'])} up.")
    return _ticket(ws, "exits", says, *_exit_words(rules, t["seen"]["buy_price"]),
                   stock=t["stock"], trade=t["ticket"], rules=rules)  # fmt: skip


def prepare_sell(ws: Workspace, trade: str) -> dict:
    t = _find(ws, trade)
    if t["goal"] == "sell":
        raise WorkspaceError(f"{t['stock']} is already being sold")
    if not t["seen"].get("bought_shares"):
        says = [f"Paper trade: call off the order to buy {t['stock']}. If some of it was bought in "
                "the meantime, that part is sold."]  # fmt: skip
    else:
        row = _row(t)
        says = [f"Paper trade: sell all {_shares(t['seen']['bought_shares'])} of {t['stock']} at "
                "the market price."]  # fmt: skip
        if t["rules"]:
            says.append("Its exit rule ends with it.")
        if row["money_usd"] is not None:
            says.append(f"At the last price seen you are {outcome(row)}.")
        if not _is_open(_now()):
            says.append(f"The market is closed, so it sells at the open on "
                        f"{_day(_next_close(_now()).date())}.")  # fmt: skip
    return _ticket(ws, "sell", says, stock=t["stock"], trade=t["ticket"])


def waiting(ws: Workspace) -> list[dict]:
    """Tickets the person has not answered, newest first."""
    now = _now()
    return [dict(ticket=t["ticket"], kind=t["kind"], stock=t["stock"], says=t["says"],
                 expires_at=t["expires_at"]) for t in reversed(_record(ws).values())
            if t["state"] == "prepared" and _time(t["expires_at"]) > now]  # fmt: skip


# --- the person's answer -------------------------------------------------------------------------


def _open_ticket(ws: Workspace, ticket: str) -> dict:
    t = _record(ws).get(ticket)
    if t is None:
        raise WorkspaceError("no ticket with that id")
    if t["state"] != "prepared":
        raise WorkspaceError(f"that ticket was already answered ({t['state']})")
    if _time(t["expires_at"]) <= _now():
        raise WorkspaceError("that ticket is too old, because prices move. Ask for a new one")
    return t


@_said
def decline(ws: Workspace, ticket: str) -> dict:
    with _alone(ws):
        t = _open_ticket(ws, ticket)
        _write(ws, "declined", ticket)
    return dict(says=f"Nothing was done with {t['stock']}.")


@_said
def confirm(ws: Workspace, ticket: str, broker: PaperAccount | None = None) -> dict:
    """The person said yes. Never offered to an agent: only the person's own key press calls it."""
    broker = broker or PaperAccount()
    with _alone(ws):
        t = _open_ticket(ws, ticket)
        if t["kind"] == "buy":
            return _buy(ws, broker, t)
        trade = _find(ws, t["trade"])
        _write(ws, "placed", ticket)
        if t["kind"] == "exits":
            _write(ws, "goal", trade["ticket"], rules=t["rules"])
        else:
            _write(ws, "goal", trade["ticket"], goal="sell")
        news: list[str] = []
        try:
            _follow(ws, broker, trade["ticket"], news)
        except PaperError as err:
            news.append(f"Noted, but not done yet: {err}. Ontivum tries again at its next look.")
        except UNREADABLE:
            news.append("Noted, but not done yet: Alpaca's answer cannot be read. Ontivum tries "
                        "again at its next look.")  # fmt: skip
        return dict(trade=trade["ticket"], says=" ".join(news) or "Done.")


def _buy(ws: Workspace, broker: PaperAccount, t: dict) -> dict:
    """The purchase and its exit rule go out as one order, so the rule is there from the start."""
    key, rules = t["ticket"], t["rules"]
    _check_buy(ws, broker.account(), t["stock"], t["shares"] * t["max_price"])
    top, low = _prices(rules, t["guess"])
    order = dict(symbol=t["stock"], side="buy", type="limit", time_in_force="gtc",
                 qty=str(t["shares"]), limit_price=_text(t["max_price"]))  # fmt: skip
    if top or low:
        order["order_class"] = "bracket" if top and low else "oto"
    if top:
        order["take_profit"] = dict(limit_price=_text(max(top, _above(t["max_price"]))))
    if low:
        order["stop_loss"] = dict(stop_price=_text(min(low, _below(t["max_price"]))))
    _write(ws, "sending", key)  # written first: if this computer stops now, sync looks for it
    try:
        broker.send(f"ontivum-{key}-buy", **order)
    except NotSure as err:
        return dict(trade=key, says=f"Not sure whether the order arrived: {err}. It is not sent "
                    "again; Ontivum looks for it at Alpaca.")  # fmt: skip
    except PaperError as err:
        _write(ws, "refused", key, reason=str(err))
        raise
    _write(ws, "placed", key)
    news: list[str] = []
    for _ in range(4 if _is_open(_now()) else 0):
        broker.sleep(1.0)
        # the order is in; sync picks up the rest
        with contextlib.suppress(PaperError, *UNREADABLE):
            _follow(ws, broker, key, news)
        if news:
            return dict(trade=key, says=" ".join(news))
    return dict(trade=key, says=f"The order for {_shares(t['shares'])} of {t['stock']} is at "
                "Alpaca. It is not bought yet.")  # fmt: skip


def _above(price: float) -> float:
    return _tick(price + (0.01 if price >= 1 else 0.0001))


def _below(price: float) -> float:
    return _tick(price - (0.01 if price > 1 else 0.0001))


# --- what became of it ---------------------------------------------------------------------------


@_said
def sync(ws: Workspace, broker: PaperAccount | None = None) -> dict:
    """What changed since the last look, one sentence each, after repairing every exit rule."""
    broker = broker or PaperAccount()
    news, problems = [], []
    with _alone(ws):
        for t in [t for t in _record(ws).values() if _is_trade(t) and t["state"] != "done"]:
            try:
                _follow(ws, broker, t["ticket"], news)
            except PaperError as err:
                problems.append(f"{t['stock']}: {err}")
            except UNREADABLE:  # one bad answer must not keep the other trades waiting
                problems.append(f"{t['stock']}: Alpaca's answer cannot be read")
    return dict(says=news, problems=problems)


def _mine(orders: list[dict], key: str) -> list[dict]:
    """This trade's own orders. A leg has an id made by Alpaca, so it is known by its parent."""
    out = []
    for o in orders:
        if o["client_order_id"].startswith(f"ontivum-{key}-"):
            reason = o["client_order_id"].split("-")[2]
            out += [x | dict(reason=reason) for x in (o, *(o.get("legs") or []))]
    return list({o["id"]: o for o in out}.values())


def _filled(orders: list[dict], side: str) -> tuple[float, float | None, dict | None]:
    """(shares, average price, the last order that filled)"""
    got = [o for o in orders if o["side"] == side and float(o["filled_qty"] or 0) > 0]
    n = sum(float(o["filled_qty"]) for o in got)
    if not n:
        return 0.0, None, None
    paid = sum(float(o["filled_qty"]) * float(o["filled_avg_price"]) for o in got) / n
    return n, paid, max(got, key=lambda o: o.get("filled_at") or o["updated_at"])


def _look(broker: PaperAccount, t: dict) -> list[dict]:
    since = _time(t["prepared_at"]) - timedelta(days=1)
    return _mine(broker.orders(t["stock"], since), t["ticket"])


def _clear(broker: PaperAccount, t: dict) -> list[dict]:
    """Cancel this trade's waiting orders and wait until Alpaca says that they are gone."""
    for tries in range(8):
        orders = _look(broker, t)
        live = [o for o in orders if o["status"] not in OVER]
        if not live:
            return orders
        for o in live:
            if o["status"] != "pending_cancel":
                with contextlib.suppress(Refused):  # it filled, or went with its group
                    broker.cancel(o["id"])
        broker.sleep(0.25 * (tries + 1))
    raise PaperError("Alpaca has not let go of the old orders yet; trying again at the next look")


def _follow(ws: Workspace, broker: PaperAccount, key: str, news: list[str]) -> None:
    """Bring one trade to what the person asked for, starting from what Alpaca shows now.

    `news` gets a sentence for each change as it is written down, so none is lost on an error."""
    t, now = _record(ws)[key], _now()
    if t["state"] == "sending":
        if broker.find(f"ontivum-{key}-buy") is None:
            if now - _time(t["answered_at"]) >= LOST_AFTER:
                _write(ws, "refused", key, reason="the order never reached Alpaca")
                news.append(f"The order for {t['stock']} never reached Alpaca. Nothing was bought.")
            return
        _write(ws, "placed", key)
    orders = _look(broker, t)
    if not orders:
        raise PaperError("this paper account does not know the trade. Is another one connected?")
    buying = [o for o in orders if o["side"] == "buy" and o["status"] not in OVER]
    if buying and (t["goal"] == "sell" or now > _time(t["call_off_after"])):
        orders, buying = _clear(broker, t), []
    bought, paid, entry = _filled(orders, "buy")
    if not bought:
        if not buying:
            _write(ws, "done", key, seen_result="not bought")
            said = next(o["status"] for o in orders if o["side"] == "buy")
            said = "" if said == "canceled" else f" ({said})"
            news.append(f"The order for {t['stock']} was called off{said}. Nothing was spent.")
        return
    if t["seen"].get("bought_shares") != bought:
        news.append(f"Bought {_shares(bought)} of {t['stock']} at {usd(paid)} each.")
        _write(ws, "seen", key, bought_shares=bought, buy_price=paid, bought_at=entry["filled_at"],
               market_at_buy=_market(broker, entry["filled_at"], now))  # fmt: skip
    if buying:  # partly bought: the rest is still coming, and the exit rule goes with the order
        return

    last, last_at = _quietly(broker.last, t["stock"]) or (None, None)
    if last:
        market = _quietly(broker.last, MARKET)
        _write(ws, "seen", key, last_price=last, last_price_at=last_at,
               market_last=market and market[0])  # fmt: skip
    left = bought - _filled(orders, "sell")[0]
    if left > 0:
        held = broker.shares_held(t["stock"])
        if last and _looks_split(held / left, paid / last):
            _write(ws, "seen", key, problem="It looks like the stock was split. Ontivum leaves it "
                   "alone: check it at Alpaca.")  # fmt: skip
            return
        if held < left:  # sold a moment ago, or the list of holdings runs behind: look twice
            since = t["seen"].get("missing_since")
            if not since:
                _write(ws, "seen", key, missing_since=now.isoformat(timespec="seconds"))
            elif now - _time(since) >= LOST_AFTER:
                _clear(broker, t)
                _write(ws, "seen", key, why_sold="sold outside Ontivum")
                _write(ws, "done", key, seen_result="unknown")
                news.append(f"Some or all of {t['stock']} was sold outside Ontivum, so the result "
                            "is unknown and Ontivum stops following it.")  # fmt: skip
            return
        if t["seen"].get("missing_since"):
            _write(ws, "seen", key, missing_since=None)
        orders = _keep_rule(ws, broker, t, orders, bought, paid, last, now, news)
        left = bought - _filled(orders, "sell")[0]
    if left > 0:
        return
    _, got, sale = _filled(orders, "sell")
    _write(ws, "seen", key, sell_price=got, sold_at=sale["filled_at"], why_sold=_why(sale, t),
           market_at_sale=_market(broker, sale["filled_at"], now), problem=None)  # fmt: skip
    _write(ws, "done", key, seen_result="sold")
    row = _row(_record(ws)[key])
    news.append(f"Sold {t['stock']} at {usd(got)}, because {row['why_sold']}: {outcome(row)}.")


def _keep_rule(
    ws: Workspace,
    broker: PaperAccount,
    t: dict,
    orders: list[dict],
    bought: float,
    paid: float,
    last: float | None,
    now: datetime,
    news: list[str],
) -> list[dict]:
    """Make the orders waiting at Alpaca say exactly what the person's rule says."""
    key, rules = t["ticket"], t["rules"]
    top, low = _prices(rules, paid)
    due = rules["sell_by"] and _is_open(now) and now.astimezone(ET).date().isoformat() \
        >= rules["sell_by"]  # fmt: skip
    live = [o for o in orders if o["side"] == "sell" and o["status"] not in OVER]
    if any(o["type"] == "market" for o in live):
        return orders  # being sold already
    left = bought - _filled(orders, "sell")[0]
    reason = "sale" if t["goal"] == "sell" else "due" if due else None
    if reason is None:
        want = {("limit", top), ("stop", low)} - {("limit", None), ("stop", None)}
        have = {(o["type"], float(o["limit_price"] or o["stop_price"])) for o in live}
        enough = all(float(o["qty"]) - float(o["filled_qty"] or 0) == left for o in live)
        fresh = all(not o.get("expires_at") or _time(o["expires_at"]) - now > RENEW for o in live)
        if have == want and len(live) == len(want) and enough and fresh:
            if t["seen"].get("problem"):
                _write(ws, "seen", key, problem=None)
            return orders
    orders = _clear(broker, t)
    left = bought - _filled(orders, "sell")[0]  # one may have filled while it was canceled
    if left <= 0:
        return orders
    if reason is None and low and last and last <= low:
        reason = "late"
    base = dict(symbol=t["stock"], side="sell", qty=_count(left))
    name = f"ontivum-{key}-{reason or 'exit'}-{uuid.uuid4().hex[:8]}"
    try:
        if reason:
            broker.send(name, type="market", time_in_force="day", **base)
        elif top and low:
            broker.send(name, type="limit", time_in_force="gtc", order_class="oco",
                        take_profit=dict(limit_price=_text(top)),
                        stop_loss=dict(stop_price=_text(low)), **base)  # fmt: skip
        elif top:
            broker.send(name, type="limit", time_in_force="gtc", limit_price=_text(top), **base)
        elif low:
            broker.send(name, type="stop", time_in_force="gtc", stop_price=_text(low), **base)
    except PaperError as err:
        problem = f"The exit order is not in place ({err}). Ontivum tries again every minute."
        if t["seen"].get("problem") != problem:  # said once; the list keeps showing it
            news.append(f"{t['stock']} has no exit order in place right now: {err}. Ontivum tries "
                        "again every minute while it is open.")  # fmt: skip
        _write(ws, "seen", key, problem=problem)
        return orders
    if t["seen"].get("problem"):
        _write(ws, "seen", key, problem=None)
    if reason:
        broker.sleep(1.0)
        orders = _look(broker, t)
        if bought - _filled(orders, "sell")[0] > 0:
            news.append(f"{t['stock']} is being sold.")
        return orders
    if top or low:
        held = " ".join(r["says"] for r in exits(rules, paid) if r["held_by"] == "alpaca")
        news.append(f"The exit rule for {t['stock']} is in place at Alpaca: {held}")
    return _look(broker, t)


def _quietly(ask, *args):
    """A price for comparison is worth having, not worth stopping for."""
    try:
        return ask(*args)
    except PaperError:
        return None


def _market(broker: PaperAccount, at: str, now: datetime) -> float | None:
    """What the whole market cost at a moment. The bar for the last minutes does not exist yet."""
    if now - _time(at) > timedelta(minutes=5):
        return _quietly(broker.price_at, MARKET, at)
    got = _quietly(broker.last, MARKET)
    return got and got[0]


def _looks_split(more_shares: float, cheaper: float) -> bool:
    up = more_shares >= 1.5 and cheaper >= 1.4
    down = 0 < more_shares <= 0.67 and cheaper <= 0.72
    return (up or down) and 0.7 <= more_shares / cheaper <= 1.4


def _why(sale: dict, t: dict) -> str:
    if sale["reason"] in WHY:
        return WHY[sale["reason"]]
    if sale["type"] == "limit":
        return f"it was up {_pct(t['rules']['take_profit_pct'] or 0)}"
    return f"it was down {_pct(t['rules']['stop_loss_pct'] or 0)}"


# --- the list with wins and losses ---------------------------------------------------------------


def _row(t: dict) -> dict:
    seen, ended = t["seen"], t.get("seen_result")
    n, paid = seen.get("bought_shares"), seen.get("buy_price")
    sold, last = seen.get("sell_price"), seen.get("last_price")
    price = sold if ended == "sold" else last if not ended else None
    gain = price / paid - 1 if paid and price else None
    money = (price - paid) * n if gain is not None else None
    result = "waiting" if not n else "open" if not ended else "unknown" if money is None else \
        "even" if abs(money) < 0.005 else "win" if money > 0 else "loss"  # fmt: skip
    a, b = seen.get("market_at_buy"), seen.get("market_at_sale" if ended else "market_last")
    first = _time(seen["bought_at"]).astimezone(ET).date() if n else None
    end = _time(seen["sold_at"]).astimezone(ET).date() if seen.get("sold_at") else None
    until = end or _now().astimezone(ET).date()
    return dict(
        trade=t["ticket"], stock=t["stock"], shares=n or t["shares"],
        bought=first and first.isoformat(), sold=end and end.isoformat(),
        days=max(0, len(nyse().sessions_between(first, until)) - 1) if first else None,
        why_sold=seen.get("why_sold"), result=result, buy_price=paid, sell_price=sold,
        put_in_usd=n * paid if n else None, money_usd=money, costs_usd=0.0,
        benchmark_return=b / a - 1 if a and b else None, last_price=last,
        last_price_on=seen.get("last_price_at"),
        exits=[] if ended else exits(t["rules"], paid or t["guess"]),
        being_sold=t["goal"] == "sell" and not ended, problem=seen.get("problem"),
        why=t["why"]) | {"return": gain}  # fmt: skip


def outcome(row: dict) -> str:
    if row["money_usd"] is None:
        return "result unknown"
    word = row["result"] if row["result"] in ("win", "loss", "even") else \
        "even" if abs(row["money_usd"]) < 0.005 else "ahead" if row["money_usd"] > 0 else \
        "behind"  # fmt: skip
    sign = "+" if row["money_usd"] >= 0 else "-"
    return f"{word}, {sign}{cash(abs(row['money_usd']))} ({row['return']:+.1%})"


def trades(ws: Workspace) -> list[dict]:
    """Every paper trade, newest first, from disk. A purchase that never happened is left out."""
    return [_row(t) for t in reversed(_record(ws).values())
            if _is_trade(t) and t.get("seen_result") != "not bought"]  # fmt: skip
