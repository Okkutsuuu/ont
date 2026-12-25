"""Paper trades against an invented Alpaca. No network: every price and account below is made up."""

import asyncio
import http.client
import json
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

from agent import tools
from agent.server import build
from agent.workspace import Workspace
from paper import __main__ as command
from paper import broker as b
from paper import history, trades
from paper import tools as paper_tools
from paper.broker import NotSure, PaperAccount, PaperError

KEYS = ("PKTEST" + "0" * 14, "s" * 40)
MONDAY = datetime(2026, 12, 28, 15, 0, tzinfo=UTC)  # 10:00 in New York, the market is open
GONE = {"filled", "canceled", "expired", "rejected"}


def month(when, first, last):
    return dict(t=f"{when}-01T05:00:00Z", o=first, h=max(first, last) + 1, l=min(first, last) - 1,
                c=last, v=5)  # fmt: skip


class Alpaca:
    """The parts of Alpaca's paper account that matter here, with its rules on exit orders."""

    def __init__(self):
        self.now, self.open, self.cash = MONDAY, True, 100_000.0
        self.price = {"TST": 100.0, "SPY": 500.0}
        self.orders, self.asked, self.held = [], [], {"TST": 0.0}
        self.lose_answer = self.down = False
        self.no_feed = ()
        self.months = [month("2019-11", 10, 12), month("2019-12", 12, 11), month("2020-01", 11, 33),
                       month("2020-12", 33, 22)]  # fmt: skip
        self.n = 0

    def __call__(self, method, url, headers, body):
        self.asked.append((method, url))
        parts = urlsplit(url)
        q = {k: v[0] for k, v in parse_qs(parts.query).items()}
        if self.down in (True, method):
            raise OSError("no network")
        status, got = self.route(method, parts.path, q, json.loads(body) if body else None)
        if self.lose_answer and method == "POST":
            raise TimeoutError
        return status, json.dumps(got).encode()

    def route(self, method, path, q, body):
        if path == b.ORDERS and method == "POST":
            return self.new(body)
        if path == b.ORDERS:
            return 200, [o for o in self.orders if o["symbol"] == q["symbols"]]
        if path == f"{b.ORDERS}:by_client_order_id":
            hit = [o for o in self.orders if o["client_order_id"] == q["client_order_id"]]
            return (200, hit[0]) if hit else (404, dict(message="order not found"))
        if path.startswith(b.ORDERS) and method == "DELETE":
            return self.drop(path.split("/")[-1])
        if path == "/v2/account":
            worth = self.cash + sum(n * self.price[s] for s, n in self.held.items())
            return 200, dict(id="acc", status="ACTIVE", cash=str(self.cash), equity=str(worth),
                             trading_blocked=False, buying_power=str(2 * self.cash))  # fmt: skip
        if path == "/v2/clock":
            return 200, dict(is_open=self.open, next_open="x", next_close="y")
        if path == "/v2/positions":
            return 200, [dict(symbol=s, qty=str(n)) for s, n in self.held.items() if n]
        name = path.split("/")[3]
        if name not in self.price:
            return 404, dict(message="not found")
        if path.startswith("/v2/assets/"):
            kind = {"class": "us_equity"}
            return 200, dict(symbol=name, name="Test Co", tradable=True, **kind)
        if path.endswith("/trades/latest"):
            return 200, dict(trade=dict(p=self.price[name], t=self.now.isoformat()))
        if q["timeframe"] == "1Month":
            if q["feed"] in self.no_feed:
                return 403, dict(message="subscription does not permit querying recent SIP data")
            return 200, dict(bars=self.months)
        return 200, dict(bars=[dict(o=self.price[name])])

    def new(self, x):
        def order(**facts):
            self.n += 1
            return dict(id=f"o{self.n}", symbol=x["symbol"], qty=x["qty"], filled_qty="0",
                        filled_avg_price=None, filled_at=None, limit_price=None, stop_price=None,
                        updated_at=self.now.isoformat(), legs=None,
                        expires_at=(self.now + timedelta(days=90)).isoformat()) | facts  # fmt: skip

        if any(o["client_order_id"] == x["client_order_id"] for o in self.orders):
            return 422, dict(message="client_order_id must be unique")
        group = x.get("order_class", "simple")
        top, low = x.get("take_profit"), x.get("stop_loss")
        for p in (x.get("limit_price"), x.get("stop_price"), (top or {}).get("limit_price"),
                  (low or {}).get("stop_price")):  # fmt: skip
            assert p is None or isinstance(p, str) and len(p.partition(".")[2]) <= 2 + 2 * (
                float(p) < 1), p  # fmt: skip
        if group == "bracket" and not (top and low) or group == "oto" and bool(top) == bool(low):
            return 422, dict(message="wrong legs")
        if group == "oco" and not (top and low and x["type"] == "limit" and x["side"] == "sell"):
            return 422, dict(message="wrong oco")
        if x["side"] == "sell":
            busy = sum(float(o["qty"]) for o in self.orders
                       if o["side"] == "sell" and o["symbol"] == x["symbol"]
                       and o["status"] not in GONE)  # fmt: skip
            if float(x["qty"]) > self.held[x["symbol"]] - busy:
                return 403, dict(message="insufficient qty available for order")
            if x["type"] == "stop" and float(x["stop_price"]) >= self.price[x["symbol"]]:
                return 422, dict(message="stop price must be below the market")
        legs = []
        if group in ("bracket", "oto"):
            legs = [order(client_order_id=f"theirs-{self.n}-{k}", side="sell", status="held",
                          type=k, **{f"{k}_price": v}) for k, v in
                    (("limit", top and top["limit_price"]), ("stop", low and low["stop_price"]))
                    if v]  # fmt: skip
        if group == "oco":
            legs = [order(client_order_id=f"theirs-{self.n}", side="sell", status="held",
                          type="stop", stop_price=low["stop_price"])]  # fmt: skip
            x["limit_price"] = top["limit_price"]
        made = order(client_order_id=x["client_order_id"], side=x["side"], type=x["type"],
                     status="new", limit_price=x.get("limit_price"),
                     stop_price=x.get("stop_price"), legs=legs or None)  # fmt: skip
        self.orders.append(made)
        return 200, made

    def flat(self):
        return [(o, x) for o in self.orders for x in (o, *(o["legs"] or []))]

    def drop(self, key):
        for parent, o in self.flat():
            if o["id"] == key:
                if o["status"] in GONE:
                    return 422, dict(message="order is not cancelable")
                for x in (parent, *(parent["legs"] or [])):
                    if x["status"] not in GONE:
                        x["status"] = "canceled"
                return 204, {}
        return 404, dict(message="order not found")

    def fill(self, o, n=None, price=None):
        price, left = price or self.price[o["symbol"]], float(o["qty"]) - float(o["filled_qty"])
        n = min(n or left, left)
        had = float(o["filled_qty"])
        paid = (had * float(o["filled_avg_price"] or 0) + n * price) / (had + n)
        o |= dict(filled_qty=str(had + n), filled_avg_price=str(paid),
                  filled_at=self.now.isoformat().replace("+00:00", ".123456789Z"),
                  status="filled" if n == left else "partially_filled")  # fmt: skip
        sign = 1 if o["side"] == "buy" else -1
        self.held[o["symbol"]] += sign * n
        self.cash -= sign * n * price

    def tick(self, _seconds=0):
        """What would fill now does."""
        for parent, o in self.flat() if self.open else []:
            if o["status"] in GONE:
                continue
            waits = o is not parent and parent["side"] == "buy" and parent["status"] != "filled"
            px, lim, stop = self.price[o["symbol"]], o["limit_price"], o["stop_price"]
            hit = o["type"] == "market" or (lim and (px <= float(lim) if o["side"] == "buy"
                                                     else px >= float(lim))) \
                or (stop and px <= float(stop))  # fmt: skip
            if waits or not hit:
                continue
            self.fill(o)
            if o["side"] == "sell":
                for x in (parent, *(parent["legs"] or [])):
                    if x["status"] not in GONE:
                        x["status"] = "canceled"

    def waiting(self):
        """What waits to sell at Alpaca: {(kind, price)}"""
        return {(o["type"], float(o["limit_price"] or o["stop_price"] or 0))
                for p, o in self.flat() if o["side"] == "sell" and o["status"] not in GONE
                and (p["side"] == "sell" or p["status"] == "filled")}  # fmt: skip


@pytest.fixture
def alpaca(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRM_ENGINE_HOME", str(tmp_path))
    fake = Alpaca()
    monkeypatch.setattr(trades, "_now", lambda: fake.now)
    fake.account = PaperAccount(KEYS, fake, sleep=fake.tick)
    monkeypatch.setattr(paper_tools, "_account", fake.account)
    fake.ws = Workspace()
    return fake


def ask(name, *args, **kwargs):
    return tools.TOOLS[name](*args, **kwargs)


def buy(alpaca, **how):
    got = ask("prepare_paper_buy", "TST", **(dict(shares=10) | how))
    return trades.confirm(alpaca.ws, got["ticket"], alpaca.account)


def look(alpaca):
    alpaca.tick()
    return trades.sync(alpaca.ws, alpaca.account)


def only(alpaca):
    (row,) = trades.trades(alpaca.ws)
    return row


# --- real money is out of reach ------------------------------------------------------------------


def test_the_only_places_that_can_be_reached(alpaca):
    assert b.TRADING.startswith("paper-") and b.PRICES.startswith("data.")
    for host in (b.TRADING.removeprefix("paper-"), "example.org", f"x@{b.TRADING}",
                 f"{b.TRADING}:444"):  # fmt: skip
        with pytest.raises(PaperError, match="only Alpaca's paper account"):
            alpaca.account._ask("GET", host, "/v2/account")
    with pytest.raises(PaperError, match="only Alpaca's paper account"):
        alpaca.account._ask("POST", b.PRICES, "/x", body={})
    assert not alpaca.asked


def test_nothing_in_the_environment_changes_the_address(alpaca, monkeypatch):
    for name in ("APCA_API_BASE_URL", "ALPACA_BASE_URL", "ALPACA_PAPER", "APCA_API_KEY_ID"):
        monkeypatch.setenv(name, "https://example.org")
    alpaca.account.account()
    assert {urlsplit(u).hostname for _, u in alpaca.asked} == {b.TRADING}


def test_a_live_key_is_never_sent(alpaca, monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER_KEY_ID", "AK" + "0" * 18)
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "s" * 40)
    with pytest.raises(PaperError, match="live account"):
        PaperAccount(transport=alpaca).account()
    assert not alpaca.asked


def test_redirects_are_not_followed():
    handler = b._NoRedirect()
    assert handler.redirect_request(None, None, 302, "", {}, "https://example.org") is None


def test_no_keys_says_how_to_connect(alpaca, monkeypatch):
    monkeypatch.setattr(b.sys, "platform", "linux")
    monkeypatch.delenv("ALPACA_PAPER_KEY_ID", raising=False)
    monkeypatch.setattr(paper_tools, "_account", PaperAccount(transport=alpaca))
    assert "`ont account`" in ask("paper_account")["error"]


def test_the_keychain_item_of_the_mac_app_is_read(monkeypatch):
    text = "\n".join(KEYS)
    assert b.keychain_text(text.encode().hex() + "\n") == text
    assert b.keychain_text("plain words\n") == "plain words"
    lines = []

    def security(line):
        lines.append(line)
        return type("Done", (), dict(stdout=text.encode().hex()))

    monkeypatch.setattr(b, "_security", security)
    monkeypatch.setattr(b.sys, "platform", "darwin")
    monkeypatch.delenv("ALPACA_PAPER_KEY_ID", raising=False)
    b.save_keys(*KEYS)
    assert b.load_keys() == KEYS and b.KEYCHAIN[0] in lines[0]


@pytest.mark.parametrize(("answer", "said"), [
    ((401, b""), "did not accept the keys"), ((403, b'{"message":"forbidden."}'), "keys"),
    ((403, b'{"message":"insufficient buying power"}'), "Alpaca said no: insufficient"),
    ((200, b""), "cannot be read"), ((200, b"<html>"), "cannot be read"),
    ((302, b""), "another address"), ((429, b""), "limit"),
])  # fmt: skip
def test_answers_that_are_not_a_yes(answer, said):
    account = PaperAccount(KEYS, lambda *a: answer)
    with pytest.raises(PaperError, match=said) as e:
        account.send("x", symbol="TST")
    assert KEYS[0] not in str(e.value) and KEYS[1] not in str(e.value)


# --- only the person's yes places a trade --------------------------------------------------------


def test_an_agent_can_prepare_but_not_place(alpaca):
    got = ask("prepare_paper_buy", "tst", dollars=1000, take_profit_pct=20)
    assert "buy 9 shares of TST" in got["says"] and "up 20%, at $120.00" in got["says"]
    assert "there is no stop" in got["says"] and "Not financial advice" in got["says"]
    assert "No test backs this trade" in got["says"]
    assert not alpaca.orders and trades.trades(alpaca.ws) == []
    assert [t["ticket"] for t in trades.waiting(alpaca.ws)] == [got["ticket"]]
    assert not {n for n in tools.TOOLS if "confirm" in n or "place" in n}


def names(role):
    return {t.name for t in asyncio.run(build(role).list_tools())}


def test_only_the_agent_the_person_talks_with_sees_the_account():
    assert set(paper_tools.NAMES) <= names("all")
    for role in ("proposer", "orchestrator", "blind"):
        assert not set(paper_tools.NAMES) & names(role)
    assert "paper trades" in build("all").instructions
    assert "paper trades" not in build("proposer").instructions


def test_agents_get_the_whole_instructions():
    """Claude Code cuts a server's instructions and a tool's description at 2,048 characters."""
    server = build("all")
    texts = [server.instructions, *(t.description for t in asyncio.run(server.list_tools()))]
    assert max(map(len, texts)) <= 2048


def test_a_yes_works_once_and_not_for_long(alpaca):
    ticket = ask("prepare_paper_buy", "TST", shares=1)["ticket"]
    alpaca.now += timedelta(minutes=16)
    assert "too old" in trades.confirm(alpaca.ws, ticket, alpaca.account)["error"]
    assert trades.waiting(alpaca.ws) == []
    ticket = ask("prepare_paper_buy", "TST", shares=1)["ticket"]
    assert "Bought 1 share" in trades.confirm(alpaca.ws, ticket, alpaca.account)["says"]
    assert "already answered" in trades.confirm(alpaca.ws, ticket, alpaca.account)["error"]
    assert len(alpaca.orders) == 1


def test_a_no_is_final(alpaca):
    ticket = ask("prepare_paper_buy", "TST", shares=1)["ticket"]
    trades.decline(alpaca.ws, ticket)
    assert "error" in trades.confirm(alpaca.ws, ticket, alpaca.account) and not alpaca.orders


@pytest.mark.parametrize(("price", "said"), [(100, "even, +$0.00"), (101, "ahead, +$10.00"),
                                             (99, "behind, -$10.00")])  # fmt: skip
def test_a_sell_ticket_says_where_the_trade_stands(alpaca, price, said):
    buy(alpaca)
    alpaca.price["TST"] = float(price)
    look(alpaca)
    assert f"you are {said}" in str(ask("prepare_paper_sell", "TST"))


def test_the_command_needs_a_person_at_the_keyboard(alpaca, monkeypatch, capsys):
    ask("prepare_paper_buy", "TST", shares=1)
    monkeypatch.setattr("sys.stdin", type("Pipe", (), dict(isatty=lambda s: False))())
    assert command.main(["confirm"]) == 2 and not alpaca.orders
    monkeypatch.setattr("sys.stdin", type("Desk", (), dict(isatty=lambda s: True))())
    monkeypatch.setattr("builtins.input", lambda _: "yes please")  # only the whole word does it
    assert command.main(["confirm"]) == 0 and not alpaca.orders and trades.waiting(alpaca.ws)
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    monkeypatch.setattr(trades, "PaperAccount", lambda: alpaca.account)
    assert command.main(["confirm"]) == 0 and len(alpaca.orders) == 1
    assert command.main(["trades"]) == 0
    assert "TST" in capsys.readouterr().out


def test_no_at_the_keyboard_ends_the_ticket(alpaca, monkeypatch):
    ask("prepare_paper_buy", "TST", shares=1)
    monkeypatch.setattr("sys.stdin", type("Desk", (), dict(isatty=lambda s: True))())
    monkeypatch.setattr("builtins.input", lambda _: "no")
    assert command.main(["confirm"]) == 0 and not trades.waiting(alpaca.ws) and not alpaca.orders


@pytest.mark.parametrize(("how", "said"), [
    (dict(shares=1.5), "whole shares"), (dict(shares=None), "say how much"),
    (dict(dollars=50, shares=None), "Whole shares only"), (dict(shares=10_000), "free"),
    (dict(take_profit_pct=0.2), "20 means 20%"), (dict(stop_loss_pct=100), "from 1 to 95"),
    (dict(sell_by="2026-12-28"), "after today"), (dict(sell_by="2027-01-01"), "closed"),
    (dict(sell_by="soon"), "date like"), (dict(shares=-1), "above zero"),
    (dict(run="20260101T000000000000-breakout"), "no saved test"),
])  # fmt: skip
def test_a_ticket_that_makes_no_sense_is_refused(alpaca, how, said):
    assert said in ask("prepare_paper_buy", "TST", **(dict(shares=1) | how))["error"]
    assert not trades.waiting(alpaca.ws)


def test_an_unknown_stock_is_refused(alpaca):
    assert "error" in ask("prepare_paper_buy", "NOPE", shares=1)


# --- exit rules ----------------------------------------------------------------------------------


def test_sell_at_20_percent_works_with_everything_here_switched_off(alpaca):
    alpaca.open = False  # bought in the evening, and Ontivum is closed right after
    alpaca.now = MONDAY - timedelta(hours=4)
    assert "not bought yet" in buy(alpaca, take_profit_pct=20)["says"]
    alpaca.open, alpaca.now = True, MONDAY
    alpaca.tick()
    alpaca.price["TST"] = 121.0
    alpaca.now += timedelta(days=9)
    alpaca.tick()
    assert alpaca.held["TST"] == 0  # sold by Alpaca alone
    said = trades.sync(alpaca.ws, alpaca.account)["says"]
    assert "Bought 10 shares" in said[0] and "because it was up 20%: win, +$210.00" in said[-1]


def test_the_rule_counts_from_the_price_really_paid(alpaca):
    got = ask("prepare_paper_buy", "TST", shares=10, take_profit_pct=20, stop_loss_pct=10)
    alpaca.price["TST"] = 100.5  # moved between the ticket and the yes
    said = trades.confirm(alpaca.ws, got["ticket"], alpaca.account)["says"]
    assert "at $100.50 each" in said and "$120.60" in said
    assert alpaca.waiting() == {("limit", 120.6), ("stop", 90.45)}
    before = len(alpaca.orders)
    look(alpaca)
    assert len(alpaca.orders) == before  # nothing to repair, nothing sent


@pytest.mark.parametrize(("rule", "price", "result", "why"), [
    (dict(take_profit_pct=20, stop_loss_pct=10), 125.0, "win", "it was up 20%"),
    (dict(take_profit_pct=20, stop_loss_pct=10), 85.0, "loss", "it was down 10%"),
    (dict(take_profit_pct=20), 120.0, "win", "it was up 20%"),
    (dict(stop_loss_pct=5), 95.0, "loss", "it was down 5%"),
])  # fmt: skip
def test_wins_and_losses(alpaca, rule, price, result, why):
    buy(alpaca, **rule)
    assert only(alpaca)["result"] == "open" and only(alpaca)["sold"] is None
    alpaca.price |= {"TST": price, "SPY": 505.0}
    alpaca.now += timedelta(days=1)
    look(alpaca)
    row = only(alpaca)
    assert (row["result"], row["why_sold"], row["days"]) == (result, why, 1)
    assert row["money_usd"] == pytest.approx((price - 100) * 10)
    assert row["return"] == pytest.approx(price / 100 - 1)
    assert row["benchmark_return"] == pytest.approx(0.01)
    assert row["bought"] == "2026-12-28" and row["sold"] == "2026-12-29" and row["exits"] == []


def test_sell_by_a_date_happens_only_when_ontivum_looks(alpaca):
    buy(alpaca, sell_by="2026-12-30", stop_loss_pct=10)
    assert [x["held_by"] for x in only(alpaca)["exits"]] == ["alpaca", "ontivum"]
    alpaca.now += timedelta(days=1)
    look(alpaca)
    assert only(alpaca)["result"] == "open"
    alpaca.now += timedelta(days=2)
    alpaca.tick()
    assert alpaca.held["TST"] == 10  # past the date, nobody looked
    look(alpaca)
    assert only(alpaca)["why_sold"] == "its sell-by date came" and alpaca.held["TST"] == 0
    assert alpaca.waiting() == set()


def test_a_missing_exit_order_is_put_back(alpaca):
    buy(alpaca, take_profit_pct=20, stop_loss_pct=10)
    for o in list(alpaca.waiting()):
        assert o in {("limit", 120.0), ("stop", 90.0)}
    for _, o in alpaca.flat():
        if o["side"] == "sell":
            o["status"] = "expired" if o["status"] not in GONE else o["status"]
    assert alpaca.waiting() == set()
    look(alpaca)
    assert alpaca.waiting() == {("limit", 120.0), ("stop", 90.0)}


def test_a_stop_passed_while_no_order_was_there_sells_now(alpaca):
    buy(alpaca, stop_loss_pct=10)
    for _, o in alpaca.flat():
        if o["side"] == "sell":
            o["status"] = "expired"
    alpaca.price["TST"] = 80.0
    look(alpaca)
    assert only(alpaca)["result"] == "loss" and "past your stop" in only(alpaca)["why_sold"]


def test_exit_orders_are_renewed_before_alpaca_drops_them(alpaca):
    buy(alpaca, take_profit_pct=50)
    alpaca.now += timedelta(days=70)
    look(alpaca)
    assert len(alpaca.orders) == 1  # twenty days left: nothing to do yet
    alpaca.now += timedelta(days=10)
    look(alpaca)
    assert len(alpaca.orders) == 2 and alpaca.waiting() == {("limit", 150.0)}


def test_the_person_changes_the_rule_and_then_sells(alpaca):
    buy(alpaca, take_profit_pct=20)
    got = ask("prepare_paper_exit", "tst", take_profit_pct=30, stop_loss_pct=5)
    assert alpaca.waiting() == {("limit", 120.0)}  # only a ticket so far
    trades.confirm(alpaca.ws, got["ticket"], alpaca.account)
    assert alpaca.waiting() == {("limit", 130.0), ("stop", 95.0)}
    alpaca.price["TST"] = 104.0
    look(alpaca)
    got = ask("prepare_paper_sell", "TST")
    assert "ahead, +$40.00 (+4.0%)" in got["says"]
    assert "you sold it: win" in trades.confirm(alpaca.ws, got["ticket"], alpaca.account)["says"]
    assert alpaca.held["TST"] == 0 and alpaca.waiting() == set()
    assert "no open paper trade" in ask("prepare_paper_sell", "TST")["error"]


def test_two_trades_in_one_stock_and_borrowed_money_are_refused(alpaca):
    alpaca.price["OTH"], alpaca.held["OTH"] = 100.0, 0.0
    alpaca.open = False
    buy(alpaca, shares=600)
    assert "already have a paper trade" in ask("prepare_paper_buy", "TST", shares=1)["error"]
    assert "free" in ask("prepare_paper_buy", "OTH", shares=500)["error"]  # 60,600 is spoken for


def test_up_20_percent_is_never_a_cent_short():
    rules = dict(take_profit_pct=20, stop_loss_pct=10, sell_by=None)
    assert trades._prices(rules, 100.01) == (120.02, 90.01)
    assert trades._prices(rules, 0.5) == (0.6, 0.45)


# --- when things go wrong ------------------------------------------------------------------------


def test_a_lost_answer_never_buys_twice(alpaca):
    ticket = ask("prepare_paper_buy", "TST", shares=10, take_profit_pct=20)["ticket"]
    alpaca.lose_answer = True  # the order arrives, the answer does not
    assert "Not sure" in trades.confirm(alpaca.ws, ticket, alpaca.account)["says"]
    alpaca.lose_answer = False
    assert "Bought 10 shares" in look(alpaca)["says"][0]
    assert sum(o["side"] == "buy" for o in alpaca.orders) == 1 and alpaca.held["TST"] == 10


def test_an_order_that_never_arrived_is_forgotten(alpaca):
    ticket = ask("prepare_paper_buy", "TST", shares=10)["ticket"]
    alpaca.down = True  # the account cannot be read, so nothing is sent and yes can be said again
    assert "no connection" in trades.confirm(alpaca.ws, ticket, alpaca.account)["error"]
    alpaca.down = "POST"
    assert "Not sure" in trades.confirm(alpaca.ws, ticket, alpaca.account)["says"]
    alpaca.down = False
    assert look(alpaca)["says"] == [] and only(alpaca)["result"] == "waiting"
    alpaca.now += timedelta(minutes=4)
    assert "never reached Alpaca" in look(alpaca)["says"][0]
    assert trades.trades(alpaca.ws) == [] and not alpaca.orders


def test_a_purchase_that_does_not_fill_is_called_off(alpaca):
    got = ask("prepare_paper_buy", "TST", shares=10, max_price=95)
    assert "only buys if that drops" in got["says"]
    trades.confirm(alpaca.ws, got["ticket"], alpaca.account)
    look(alpaca)
    assert only(alpaca)["result"] == "waiting"
    alpaca.now += timedelta(hours=7)  # after the close
    assert "was called off. Nothing was spent" in look(alpaca)["says"][0]
    assert trades.trades(alpaca.ws) == [] and alpaca.held["TST"] == 0


def test_an_error_after_the_purchase_does_not_hide_it(alpaca, monkeypatch):
    def broken(symbol):
        raise PaperError("no answer")

    with monkeypatch.context() as m:
        m.setattr(alpaca.account, "shares_held", broken)
        assert "Bought 10 shares" in buy(alpaca, take_profit_pct=20)["says"]
        assert "no answer" in look(alpaca)["problems"][0]
    assert look(alpaca)["problems"] == [] and only(alpaca)["result"] == "open"


def test_a_part_that_was_bought_keeps_its_rule(alpaca):
    got = ask("prepare_paper_buy", "TST", shares=10, max_price=95, take_profit_pct=20)
    trades.confirm(alpaca.ws, got["ticket"], alpaca.account)
    alpaca.fill(alpaca.orders[0], 4, 95.0)
    alpaca.now += timedelta(hours=7)
    look(alpaca)
    assert only(alpaca)["shares"] == 4 and alpaca.waiting() == {("limit", 114.0)}


def test_a_refused_exit_order_is_reported_and_tried_again(alpaca):
    buy(alpaca, take_profit_pct=20)
    for _, o in alpaca.flat():
        if o["side"] == "sell":
            o["status"] = "expired"
    good, alpaca.new = alpaca.new, lambda x: (403, dict(message="not now"))
    assert "no exit order in place" in look(alpaca)["says"][0]
    assert "not now" in only(alpaca)["problem"]
    alpaca.new = good
    look(alpaca)
    assert only(alpaca)["problem"] is None and alpaca.waiting() == {("limit", 120.0)}


def test_shares_sold_somewhere_else_are_not_guessed_at(alpaca):
    buy(alpaca)
    alpaca.held["TST"] = 0.0
    assert look(alpaca)["says"] == [] and only(alpaca)["result"] == "open"  # look twice
    alpaca.now += timedelta(minutes=5)
    assert "sold outside Ontivum" in look(alpaca)["says"][0]
    assert only(alpaca)["result"] == "unknown" and only(alpaca)["money_usd"] is None


def test_a_stock_split_does_not_look_like_a_crash(alpaca):
    buy(alpaca, stop_loss_pct=10)
    for _, o in alpaca.flat():
        if o["side"] == "sell":
            o["status"] = "canceled"
    alpaca.price["TST"], alpaca.held["TST"] = 50.0, 20.0
    look(alpaca)
    assert only(alpaca)["result"] == "open" and "split" in only(alpaca)["problem"]
    assert alpaca.held["TST"] == 20


def test_shares_from_elsewhere_are_left_alone(alpaca):
    alpaca.held["TST"] = 7.0
    buy(alpaca, take_profit_pct=20)
    alpaca.price["TST"] = 130.0
    look(alpaca)
    assert alpaca.held["TST"] == 7.0


def test_no_connection_keeps_the_yes(alpaca):
    buy(alpaca, take_profit_pct=20)
    ticket = ask("prepare_paper_sell", "TST")["ticket"]
    alpaca.down = True
    assert "Noted, but not done yet" in trades.confirm(alpaca.ws, ticket, alpaca.account)["says"]
    alpaca.down = False
    look(alpaca)
    look(alpaca)
    assert only(alpaca)["why_sold"] == "you sold it"
    with pytest.raises(NotSure):
        PaperAccount(KEYS, lambda *a: (502, b"")).send("x")


# --- advice --------------------------------------------------------------------------------------


def test_advice_starts_with_what_was_not_found(alpaca):
    got = ask("what_the_tests_say")
    assert "no tests on real stocks yet" in got["summary"] and got["matches_now"] == []
    tools.TOOLS["demo_dataset"]()
    run = tools.TOOLS["test_idea"]("demo", "breakout")["run"]
    got = ask("what_the_tests_say")
    assert got["left_out_made_up_tests"] == 1 and "no tests" in got["summary"]
    said = ask("prepare_paper_buy", "TST", shares=1, run=run)["says"]
    assert "made-up prices" in said


def test_a_ticket_repeats_the_engines_verdict_not_the_agents(alpaca, monkeypatch):
    proof = dict(verdict="no_reliable_edge", trades=80,
                 meaning="The average simulated trade cannot be told apart from luck.")  # fmt: skip
    run = dict(run="20260101T000000000000-breakout", idea="breakout", symbols=["AAA"],
               synthetic=False, dataset="d", configurations=[{}], evidence=proof)  # fmt: skip
    monkeypatch.setattr(Workspace, "runs", lambda self: [run])
    said = ask("prepare_paper_buy", "TST", shares=1, run=run["run"], why="A sure win!")["says"]
    assert "cannot be told apart from luck. It did not include TST." in said
    assert "sure win" not in said
    got = ask("what_the_tests_say")
    assert "None did better than luck explains" in got["summary"] and got["beat_luck"] == 0
    assert "no tests that include TST" in ask("what_the_tests_say", "tst")["summary"]


def test_the_account_and_the_list(alpaca):
    assert ask("paper_account")["value_usd"] == 100_000 and ask("paper_account")["pretend_money"]
    buy(alpaca, take_profit_pct=20)
    alpaca.price["TST"] = 125.0
    alpaca.tick()
    got = ask("list_paper_trades")
    assert (got["wins"], got["losses"]) == (1, 0) and "win, +$250.00" in got["news"][0]
    alpaca.down = True
    assert ask("list_paper_trades")["total"] == 1  # the list itself needs no connection


# --- what a stock did over the years -------------------------------------------------------------


@pytest.fixture
def no_key(monkeypatch):
    monkeypatch.delenv("TWELVEDATA_API_KEY", raising=False)


def test_a_stocks_years_come_from_the_paper_account(alpaca, no_key):
    got = ask("price_history", "tst")
    assert (got["stock"], got["source"], got["change"]) == ("TST", "Alpaca", 1.2)
    # a year is measured from the last price of the year before
    assert [(y["year"], y["start"], y["end"], y["change"]) for y in got["years"]] == [
        (2019, 10, 11, 0.1), (2020, 11, 22, 1.0)]  # fmt: skip
    assert got["years"][1]["high"] == 34 and got["years"][1]["low"] == 10
    assert got["starts_late"] and not got["ends_early"]
    url = alpaca.asked[-1][1]
    assert "adjustment=split" in url and "feed=sip" in url and "data.alpaca.markets" in url
    alpaca.no_feed = ("sip",)
    assert "IEX" in ask("price_history", "TST")["source"]
    assert not alpaca.orders


def test_what_is_missing_for_the_years_is_said(alpaca, no_key, monkeypatch):
    assert "ticker, such as TSLA" in ask("price_history", "TESLA")["error"]
    alpaca.down = True
    assert "no connection to Alpaca" in ask("price_history", "TST")["error"]
    monkeypatch.setattr(paper_tools, "_account", PaperAccount(None, alpaca))
    monkeypatch.setattr(b, "load_keys", lambda: (_ for _ in ()).throw(PaperError(b.CONNECT)))
    said = ask("price_history", "TST")["error"]
    assert "`ont account`" in said and "`ont key`" in said and "made up" not in said
    ask("demo_dataset")
    assert "made up" in ask("price_history", "TST")["error"]  # they can't stand in for it
    demo = Workspace().datasets()[0]["symbols"][0]
    assert ask("price_history", demo)["source"] == "made up, demo"  # this one is nothing else


def test_saved_real_prices_and_twelve_data_answer_too(alpaca, no_key, monkeypatch):
    alpaca.down = True
    days = pd.DataFrame(dict(
        date=["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03"], symbol="TST",
        open=[10.0, 11, 12, 13], high=[14.0] * 4, low=[9.0] * 4, close=[10.0, 10, 12, 15],
        volume=[1000] * 4))  # fmt: skip
    Workspace().save_dataset("mine", days, symbols=["TST"], benchmark=None, source="somewhere")
    got = ask("price_history", "TST")
    assert got["source"] == "your saved prices, mine" and got["years"][1]["change"] == 0.5
    assert got["starts_late"] and got["ends_early"]
    monkeypatch.setenv("TWELVEDATA_API_KEY", "k")
    monkeypatch.setattr(history.PublicData, "daily_prices", lambda self, stock, start: days)
    assert ask("price_history", "TST")["source"] == "Twelve Data"


# --- what may go wrong at the yes, and with Alpaca's answers -------------------------------------


def test_every_yes_is_checked_against_the_ones_before_it(alpaca):
    alpaca.open = False
    keys = [ask("prepare_paper_buy", "TST", dollars=99_000)["ticket"] for _ in range(3)]
    said = [trades.confirm(alpaca.ws, k, alpaca.account) for k in keys]
    assert "error" not in said[0]
    assert all("already have a paper trade in TST" in x["error"] for x in said[1:])
    assert len(alpaca.orders) == 1


def test_two_purchases_cannot_spend_the_same_cash(alpaca):
    alpaca.open = False
    alpaca.price["OTHER"], alpaca.held["OTHER"] = 100.0, 0.0
    keys = [ask("prepare_paper_buy", s, dollars=alpaca.cash * 0.9)["ticket"]
            for s in ("TST", "OTHER")]  # fmt: skip
    said = [trades.confirm(alpaca.ws, k, alpaca.account) for k in keys]
    assert "error" not in said[0] and "free" in said[1]["error"] and len(alpaca.orders) == 1


@pytest.mark.parametrize("broken", [http.client.IncompleteRead(b""), http.client.BadStatusLine("")])
def test_an_answer_cut_short_is_not_a_no(alpaca, broken):
    def cut(method, *rest):
        got = alpaca(method, *rest)
        if method == "POST":
            raise broken
        return got

    key = ask("prepare_paper_buy", "TST", shares=10)["ticket"]
    said = trades.confirm(alpaca.ws, key, PaperAccount(KEYS, cut, sleep=alpaca.tick))
    assert "Not sure whether the order arrived" in said["says"]
    look(alpaca)
    assert only(alpaca)["result"] == "open"

    def always(*_):
        raise broken

    problems = trades.sync(alpaca.ws, PaperAccount(KEYS, always))["problems"]
    assert "no connection" in problems[0]


def test_a_timeout_at_alpaca_is_not_a_no():
    with pytest.raises(b.NotSure):
        PaperAccount(KEYS, lambda *_: (408, b"")).send("x")


@pytest.mark.parametrize("answer", [b"[]", b"{}", b"null", b'{"cash": "NaN", "equity": "1"}',
                                    b"[" * 100_000])  # fmt: skip
def test_an_account_that_makes_no_sense_is_refused(answer):
    with pytest.raises(b.PaperError):
        PaperAccount(KEYS, lambda *_: (200, answer)).account()


def test_one_unreadable_answer_does_not_stop_the_other_trades(alpaca):
    alpaca.price["OTHER"], alpaca.held["OTHER"] = 100.0, 0.0
    buy(alpaca)
    key = ask("prepare_paper_buy", "OTHER", shares=1)["ticket"]
    trades.confirm(alpaca.ws, key, alpaca.account)
    look(alpaca)

    def odd(method, url, *rest):
        return (200, b'[{"side": "buy"}]') if "symbols=TST" in url else alpaca(method, url, *rest)

    got = trades.sync(alpaca.ws, PaperAccount(KEYS, odd, sleep=alpaca.tick))
    assert got["problems"] == ["TST: Alpaca's answer cannot be read"]


def test_half_a_line_does_not_stop_the_trades(alpaca):
    buy(alpaca, stop_loss_pct=10)
    file = alpaca.ws.home / "paper.jsonl"
    with open(file, "a") as f:
        f.write('{"event": "se')  # the computer stopped here
    assert look(alpaca)["problems"] == [] and only(alpaca)["result"] == "open"
    before = len(file.read_text().splitlines())
    trades._write(alpaca.ws, "seen", only(alpaca)["trade"], last_price=1.0)
    lines = file.read_text().splitlines()
    assert len(lines) == before + 1 and json.loads(lines[-1])["last_price"] == 1.0


def test_many_shares_are_written_out():
    assert trades._shares(1_234_567.0) == "1234567 shares" and trades._count(0.5) == "0.5"
    assert trades._count(100.0) == "100"


def test_an_open_address_leaves_the_account_out():
    server = build("all", trades=False)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert not names & set(paper_tools.NAMES) and "test_idea" in names
