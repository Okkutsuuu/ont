"""The person's own Twelve Data key, for real prices. The Alpaca keys are in paper/broker.py.

It comes from TWELVEDATA_API_KEY or from the macOS Keychain, and is never printed or put in a file.
"""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime, timedelta

from agent.public_data import DataError, PublicData
from paper import broker

NAME = "TWELVEDATA_API_KEY"
ITEM = ("com.ontivum.twelvedata", "api-key")
WHAT_FOR = (
    "Tests need the daily prices of whole years. They come from Twelve Data, with a free "
    "key of your own. (An Alpaca account is for paper trades and looking a stock up.)"
)
ABOUT = "Make a free account at twelvedata.com and copy your API key from its dashboard."


CONTACT = "SEC_USER_AGENT"
CONTACT_ITEM = ("com.ontivum.sec", "contact")
WHY_CONTACT = (
    "Who bought stock in their own company is public. The SEC, the American market watchdog, gives "
    "it out for free, but wants to know who downloads: a name and an email address.\n\n"
    "They are sent to the SEC only. Type both on one line."
)


class Offline(DataError):
    """What was typed may well be right: it could not be tried."""


def load() -> None:
    """Put what was saved where the clients, and the agents that are started, look for it."""
    for name, item in ((NAME, ITEM), (CONTACT, CONTACT_ITEM)):
        if not os.environ.get(name) and broker.has_keychain() \
                and (found := broker.keychain_text(broker.read_item(*item))):  # fmt: skip
            os.environ[name] = found


def _keep(item: tuple[str, str], text: str) -> None:
    """Saved means that it can be read again: the Keychain says nothing when it was refused."""
    broker.keep_item(*item, text)
    if broker.keychain_text(broker.read_item(*item)) != text:
        raise DataError("your Mac's Keychain did not keep it. It holds until you quit; try again "
                        "and allow it when the Mac asks")  # fmt: skip


def save_contact(typed: str) -> str:
    """The name and email that the SEC asks for. Nothing is sent before a download."""
    typed = " ".join(typed.split())
    if not re.fullmatch(r"\S.* \S+@\S+\.\S+", typed):
        raise DataError("write your name and then your email address, with a space between them")
    os.environ[CONTACT] = typed
    if not broker.has_keychain():
        return f"Thank you. It holds until you quit; to keep it, set {CONTACT} in your shell."
    _keep(CONTACT_ITEM, typed)
    return "Thank you. It is saved in your Mac's Keychain."


def save(typed: str) -> str:
    """Try the key first, then keep it. Returns what to tell the person."""
    typed = typed.strip()
    if not re.fullmatch(r"[A-Za-z0-9]{16,64}", typed):
        raise DataError("that does not look like a Twelve Data key. It is one word of letters and "
                        "digits")  # fmt: skip
    old, os.environ[NAME] = os.environ.get(NAME), typed
    try:
        PublicData().daily_prices("SPY", datetime.now(UTC).date() - timedelta(days=10))
    except DataError as err:
        os.environ.pop(NAME) if old is None else os.environ.update({NAME: old})
        if "no connection" in str(err):
            raise Offline("Twelve Data can't be reached, so the key could not be tried. Check your "
                          "internet connection") from None  # fmt: skip
        raise DataError("Twelve Data does not know that key. Copy it again from its dashboard"
                        if "code 401" in str(err) else
                        f"Twelve Data did not take that key ({err})") from None  # fmt: skip
    if not broker.has_keychain():
        return f"It works. It holds until you quit; to keep it, set {NAME} in your shell."
    _keep(ITEM, typed)
    return "It works, and it is saved in your Mac's Keychain. `ont stocks AAPL MSFT` uses it."
