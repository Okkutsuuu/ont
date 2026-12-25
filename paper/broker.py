"""Alpaca's paper account: the only file in the repository that can send an order.

Real money is out of reach, not switched off. The trading address is a constant and there is no
setting for it, any other host is refused before a connection opens, redirects are not followed,
and a key that looks like a live one is never sent. Alpaca itself refuses live keys at the paper
address. scripts/guard.sh fails if this file names any other Alpaca address.

The person's own keys come from ALPACA_PAPER_KEY_ID and ALPACA_PAPER_SECRET_KEY, or from the macOS
Keychain item that the Ontivum Trade app uses. They are never put in an error, a file or a log.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from urllib.parse import quote, urlencode, urlsplit

from agent.public_data import DataError, _NoRedirect, clean_symbol

TRADING = "paper-api.alpaca.markets"
PRICES = "data.alpaca.markets"  # read-only market data, the same address for every account
ORDERS = "/v2/orders"
TIMEOUT_S = 20
KEYCHAIN = ("com.ontivum.trade.alpaca-paper", "api-credentials")  # shared with the Mac app
CONNECT = ("No Alpaca paper account is connected. It is free and holds pretend money: make one at "
           "alpaca.markets, then connect it with `ont account`")  # fmt: skip

Transport = Callable[[str, str, dict, bytes | None], tuple[int, bytes]]


class PaperError(DataError):
    """Something about the paper account did not work. The message is safe to show."""


class NotSure(PaperError):
    """An order left this computer and no answer came back: it may or may not exist."""


class Refused(PaperError):
    """Alpaca understood the request and said no."""


class Unknown(Refused):
    """Alpaca has no such order, stock or price."""


def _open(method: str, url: str, headers: dict, body: bytes | None) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        opener = urllib.request.build_opener(_NoRedirect)
        with opener.open(request, timeout=TIMEOUT_S) as res:
            return res.status, res.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


# --- the person's keys ---------------------------------------------------------------------------


def check_keys(key: str, secret: str) -> tuple[str, str]:
    key, secret = key.strip(), secret.strip()
    if not re.fullmatch(r"[A-Za-z0-9]{10,64}", key) or not re.fullmatch(r"\S{20,128}", secret):
        raise PaperError("those do not look like an Alpaca key ID and secret key")
    if key.upper().startswith("AK"):
        raise PaperError("that looks like a key for a live account. Only paper keys work here: "
                         "switch to your paper account at Alpaca and make keys there")  # fmt: skip
    return key, secret


def _security(line: str) -> subprocess.CompletedProcess:
    """One `security` command over stdin, so that a key never shows in the list of processes."""
    return subprocess.run(["security", "-i"], input=line + "\n", capture_output=True, text=True,
                          timeout=120)  # fmt: skip


def keychain_text(printed: str) -> str:
    """`security -w` prints text with a line break in it, such as our item, as hex."""
    printed = printed.strip()
    if re.fullmatch(r"(0x)?([0-9a-fA-F]{2})+", printed):
        try:
            return bytes.fromhex(printed.removeprefix("0x")).decode()
        except UnicodeDecodeError:
            pass
    return printed


def has_keychain() -> bool:
    return sys.platform == "darwin"


def read_item(service: str, account: str) -> str:
    """What the Keychain has under a name; nothing when it has none."""
    try:
        return _security(f"find-generic-password -s {service} -a {account} -w").stdout
    except (OSError, subprocess.TimeoutExpired):
        raise PaperError("could not read the macOS Keychain; try again and allow it") from None


def keep_item(service: str, account: str, text: str) -> None:
    _security(f"add-generic-password -U -s {service} -a {account} -X {text.encode().hex()}")


def load_keys() -> tuple[str, str]:
    key, secret = os.environ.get("ALPACA_PAPER_KEY_ID"), os.environ.get("ALPACA_PAPER_SECRET_KEY")
    if key and secret:
        return check_keys(key, secret)
    if has_keychain():
        key, _, secret = keychain_text(read_item(*KEYCHAIN)).partition("\n")
        if key and secret:
            return check_keys(key, secret)
    raise PaperError(CONNECT)


def save_keys(key: str, secret: str) -> None:
    key, secret = check_keys(key, secret)
    if not has_keychain():
        raise PaperError("saving keys needs the macOS Keychain. Elsewhere, set "
                         "ALPACA_PAPER_KEY_ID and ALPACA_PAPER_SECRET_KEY")  # fmt: skip
    keep_item(*KEYCHAIN, f"{key}\n{secret}")
    os.environ.pop("ALPACA_PAPER_KEY_ID", None)
    if load_keys() != (key, secret):
        raise PaperError("the macOS Keychain did not keep the keys")


# --- the account ---------------------------------------------------------------------------------


class PaperAccount:
    def __init__(self, keys: tuple[str, str] | None = None, transport: Transport = _open,
                 sleep=time.sleep):  # fmt: skip
        self._keys, self._send, self.sleep = keys, transport, sleep

    def _ask(self, method: str, host: str, path: str, query: dict | None = None,
             body: dict | None = None):  # fmt: skip
        """One request. Orders and changes can only go to the paper address."""
        url = f"https://{host}{path}" + (f"?{urlencode(query)}" if query else "")
        parts = urlsplit(url)
        allowed = (TRADING, PRICES) if method == "GET" else (TRADING,)
        if parts.scheme != "https" or parts.netloc not in allowed:
            raise PaperError("only Alpaca's paper account can be reached from here")
        self._keys = check_keys(*(self._keys or load_keys()))
        headers = {"APCA-API-KEY-ID": self._keys[0], "APCA-API-SECRET-KEY": self._keys[1],
                   "Content-Type": "application/json"}  # fmt: skip
        try:
            status, raw = self._send(method, url, headers, json.dumps(body).encode()
                                     if body is not None else None)  # fmt: skip
        except (OSError, ValueError, http.client.HTTPException):  # also an answer cut short
            if method == "POST":
                raise NotSure("the connection to Alpaca broke while the order was sent") from None
            raise PaperError("no connection to Alpaca. Check your internet and try again") from None
        try:
            got = json.loads(raw) if raw else {}
        except (ValueError, RecursionError):
            got = None
        if method == "POST" and (status >= 500 or status == 408 or status < 300 and not got):
            raise NotSure(f"Alpaca's answer to the order cannot be read (status {status})")
        if 200 <= status < 300 and got is not None:
            return got
        said = str(got.get("message", ""))[:240] if isinstance(got, dict) else ""
        # Alpaca answers a bad key with a bare "forbidden." and a refused order with a reason
        if status == 401 or (status == 403 and said.strip(". ").lower() in ("", "forbidden")):
            raise PaperError(
                "Alpaca did not accept the keys. Check that they are for your paper account, or "
                "make new ones and connect them with `ont account`"
            )
        if status == 429:
            raise PaperError("Alpaca's limit on requests was reached; try again in a minute")
        if status == 404:
            raise Unknown("Alpaca does not know that")
        if 400 <= status < 500:
            raise Refused(f"Alpaca said no: {said or f'status {status}'}")
        if 300 <= status < 400:
            raise PaperError("Alpaca pointed to another address, which is not followed")
        raise PaperError(f"Alpaca is having trouble right now (status {status})")

    def connected(self) -> bool:
        try:
            self._keys = check_keys(*(self._keys or load_keys()))
        except PaperError:
            return False
        return True

    def account(self) -> dict:
        got = self._ask("GET", TRADING, "/v2/account")
        try:
            if all(math.isfinite(float(got[k])) for k in ("cash", "equity")):
                return got
        except (KeyError, TypeError, ValueError):
            pass
        raise PaperError("Alpaca's answer about the account cannot be read")

    def clock(self) -> dict:
        return self._ask("GET", TRADING, "/v2/clock")

    def asset(self, symbol: str) -> dict:
        try:
            return self._ask("GET", TRADING, f"/v2/assets/{quote(clean_symbol(symbol))}")
        except Unknown:
            raise Unknown(
                f"There is no stock called {symbol} at Alpaca. Check its ticker"
            ) from None

    def shares_held(self, symbol: str) -> float:
        for p in self._ask("GET", TRADING, "/v2/positions"):
            if p["symbol"] == symbol:
                return float(p["qty"])
        return 0.0

    def orders(self, symbol: str, after: datetime) -> list[dict]:
        """Every order for a stock since then. An exit that belongs to another order is one of its
        `legs`."""
        return self._ask("GET", TRADING, ORDERS, dict(
            status="all", symbols=symbol, after=after.isoformat(), nested="true", limit=500,
            direction="asc"))  # fmt: skip

    def find(self, client_id: str) -> dict | None:
        try:
            return self._ask("GET", TRADING, f"{ORDERS}:by_client_order_id",
                             dict(client_order_id=client_id))  # fmt: skip
        except Unknown:
            return None

    def send(self, client_id: str, **order) -> dict:
        """Sent once and never repeated: after NotSure, look for the client_id instead."""
        return self._ask("POST", TRADING, ORDERS, body=dict(client_order_id=client_id, **order))

    def cancel(self, order_id: str) -> None:
        self._ask("DELETE", TRADING, f"{ORDERS}/{quote(order_id)}")

    # --- prices ----------------------------------------------------------------------------------

    def months(self, symbol: str) -> tuple[list[dict], bool]:
        """Monthly prices since 2016, adjusted for splits, and whether they count every exchange.
        A free account gets those once they are 15 minutes old; IEX alone starts later."""
        symbol = clean_symbol(symbol)
        until = f"{datetime.now(UTC) - timedelta(minutes=20):%Y-%m-%dT%H:%M:%SZ}"
        for feed in ("sip", "iex"):
            try:
                got = self._ask("GET", PRICES, f"/v2/stocks/{quote(symbol)}/bars", dict(
                    timeframe="1Month", start="2016-01-01", end=until, limit=1000, feed=feed,
                    adjustment="split"))  # fmt: skip
            except Unknown:
                raise
            except Refused:
                if feed == "iex":
                    raise
                continue
            if got.get("bars"):
                return got["bars"], feed == "sip"
        raise Unknown(f"Alpaca has no prices for {symbol}")

    # the two below: from the IEX exchange, a few percent of all trading

    def last(self, symbol: str) -> tuple[float, str]:
        """(price, time) of the newest trade on IEX."""
        got = self._ask("GET", PRICES, f"/v2/stocks/{quote(clean_symbol(symbol))}/trades/latest",
                        dict(feed="iex")).get("trade")  # fmt: skip
        if not got:
            raise PaperError(f"no price for {symbol} on IEX")
        return float(got["p"]), got["t"]

    def price_at(self, symbol: str, when: str) -> float | None:
        """The first price at or after a moment, or None when there is none yet."""
        got = self._ask("GET", PRICES, f"/v2/stocks/{quote(clean_symbol(symbol))}/bars", dict(
            timeframe="1Min", start=when, limit=1, feed="iex", adjustment="raw"))  # fmt: skip
        return float(got["bars"][0]["o"]) if got.get("bars") else None
