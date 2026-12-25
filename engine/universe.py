"""Which rows are US common stock, per transaction.

For the signal-table pipeline: it is applied to each Form 4 transaction BEFORE the cluster tests
($100k, 2+ owners, windows); the engine does not build clusters. A transaction passes only if its
issuer and its security title pass all of:
  (i)   entityType is operating;
  (ii)  US domicile, a US state code or DC. rule "or" (primary): stateOfIncorporation or the
        business-address stateOrCountry; rule "soi_first" (sensitivity): stateOfIncorporation,
        and the business address only when stateOfIncorporation is blank;
  (iii) sic is not 6770, 6189, 6792 or 6795;
  (iv)  the security title contains COMMON as a whole word and none of PREFERRED, WARRANT,
        OPTION, RIGHT, NOTE, UNIT as a whole word with an optional trailing S; a whole
        word is bounded by the title's start or end or by a character that is not a letter or
        digit, so COMMUNITY, UNITED, BRIGHT and DENOTES do not match.
Each failing row gets the class of the first test it fails, in that order. A blank field the
test needs fails into its own class; every issuer field blank = no_submissions_record. The
issuer fields are the CURRENT SEC values (disclosed hindsight limit); current exchange, ticker
status and price availability are never inputs.
"""

from __future__ import annotations

import re

import pandas as pd

A4_COLUMNS = ("security_title", "entityType", "stateOfIncorporation", "business_stateOrCountry",
              "sic")  # fmt: skip
RULES = ("or", "soi_first")
CLASSES = (
    "pass", "no_submissions_record", "blank_entity_type", "not_operating", "blank_domicile",
    "non_us_domicile", "blank_sic", "excluded_sic", "blank_security_title", "title_no_common",
    "title_excluded_word",
)  # fmt: skip
EXCLUDED_SIC = frozenset({"6770", "6189", "6792", "6795"})
US_STATES_AND_DC = frozenset(
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH "
    "NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()
)
# Choices the rule itself leaves open; each is also tagged where it is applied. None feeds a
# verdict.
ASSUMED = (
    "ASSUMED one class per row: the first test it fails, in the order (i)-(iv)",
    "ASSUMED blank_domicile under OR when one domicile field is blank and the other non-US",
    "ASSUMED an unreadable SIC reads as blank_sic",
    "ASSUMED entityType is compared case-insensitively",
    "ASSUMED territories fail: only a US state code or DC passes",
    "ASSUMED an issuer with every field blank is no_submissions_record",
    "ASSUMED commission is scaled by the sizing m = 2 (engine/costs.py)",
)
_LD = r"[^\W_]"  # a letter or digit
_COMMON = re.compile(rf"(?<!{_LD})COMMON(?!{_LD})", re.IGNORECASE)
_EXCLUDED = re.compile(
    rf"(?<!{_LD})(?:PREFERRED|WARRANT|OPTION|RIGHT|NOTE|UNIT)S?(?!{_LD})", re.IGNORECASE
)


def _text(v) -> str:
    return "" if v is None or (isinstance(v, float) and v != v) else str(v).strip()


def _sic(v) -> str:
    """SIC as digits ("6770.0" from a float column reads as "6770"); "" if blank or unreadable
    (ASSUMED: unreadable = blank_sic)."""
    t = _text(v)
    m = re.fullmatch(r"(\d{1,4})(?:\.0+)?", t)
    return m.group(1) if m else ""


def _domicile(soi: str, bus: str, rule: str) -> str:
    us = (soi.upper() in US_STATES_AND_DC, bus.upper() in US_STATES_AND_DC)  # ASSUMED: no territory
    if rule == "or":
        if any(us):
            return "pass"
        # ASSUMED: one field blank, the other non-US -> blank_domicile
        return "blank_domicile" if not soi or not bus else "non_us_domicile"
    if soi:
        return "pass" if us[0] else "non_us_domicile"
    if bus:
        return "pass" if us[1] else "non_us_domicile"
    return "blank_domicile"


def title_class(title) -> str:
    """Test (iv) alone: pass, blank_security_title, title_no_common or title_excluded_word."""
    t = _text(title)
    if not t:
        return "blank_security_title"
    if not _COMMON.search(t):
        return "title_no_common"
    return "title_excluded_word" if _EXCLUDED.search(t) else "pass"


def a4_class(title, entity_type, soi, bus, sic, rule: str = "or") -> str:
    """The A4 class of one transaction: "pass" or the first exclusion class it falls into."""
    ent, soi, bus, code = _text(entity_type), _text(soi), _text(bus), _sic(sic)
    if not (ent or soi or bus or _text(sic)):  # ASSUMED: all blank = no_submissions_record
        return "no_submissions_record"
    if not ent:
        return "blank_entity_type"
    if ent.lower() != "operating":  # ASSUMED: case-insensitive; one class per row (first fail)
        return "not_operating"
    dom = _domicile(soi, bus, rule)
    if dom != "pass":
        return dom
    if not code:
        return "blank_sic"
    if code in EXCLUDED_SIC:
        return "excluded_sic"
    return title_class(title)


def a4_classify(rows: pd.DataFrame, rule: str = "or") -> pd.DataFrame:
    """Per-transaction a4_pass and a4_class (same index as rows) under rule "or" or
    "soi_first". Refuses rows without the A4_COLUMNS: nothing passes by default."""
    if rule not in RULES:
        raise ValueError(f"unknown A4 rule {rule!r}; known: {list(RULES)}")
    missing = [c for c in A4_COLUMNS if c not in rows.columns]
    if missing:
        raise ValueError(f"A4 transactions: missing columns {missing}")
    cls = [a4_class(*r, rule=rule) for r in rows[list(A4_COLUMNS)].itertuples(index=False)]
    return pd.DataFrame({"a4_pass": [c == "pass" for c in cls], "a4_class": cls},
                        index=rows.index)  # fmt: skip


def a4_transaction_counts(rows: pd.DataFrame) -> dict:
    """Transactions before and after the filter, per exclusion class, per rule."""
    out = {}
    for rule in RULES:
        cls = a4_classify(rows, rule)["a4_class"]
        out[rule] = dict(
            transactions_in=len(rows),
            transactions_pass=int((cls == "pass").sum()),
            by_class={c: int((cls == c).sum()) for c in CLASSES if c != "pass"},
        )
    return out
