"""The US-common-stock rule on made-up rows, known answers."""

import pandas as pd
import pytest

from engine.universe import a4_class, a4_classify, a4_transaction_counts, title_class

WORDS = ["PREFERRED", "WARRANT", "OPTION", "RIGHT", "NOTE", "UNIT"]
OK = dict(entity_type="operating", soi="DE", bus="NY", sic="3674")


def issuer(title="COMMON STOCK", rule="or", **kw):
    f = OK | kw
    return a4_class(title, f["entity_type"], f["soi"], f["bus"], f["sic"], rule=rule)


@pytest.mark.parametrize("word", WORDS + [w + "S" for w in WORDS])
def test_each_excluded_word_singular_and_plural_fails(word):
    assert title_class(f"COMMON {word}") == "title_excluded_word"
    assert title_class(f"{word.lower()} to buy common stock") == "title_excluded_word"


@pytest.mark.parametrize("title, want", [
    ("COMMON STOCK WARRANTS", "title_excluded_word"),
    ("COMMON UNITS", "title_excluded_word"),
    ("Common Stock (Restricted Stock Units)", "title_excluded_word"),
    ("COMMUNITY BANK COMMON STOCK", "pass"),
    ("COMMON STOCK, UNITED BANCORP", "pass"),
    ("BRIGHT HORIZONS COMMON STOCK", "pass"),
    ("COMMON STOCK (DENOTES CLASS A)", "pass"),
    ("Class A common stock, $0.01 par", "pass"),
    ("COMMON-STOCK", "pass"),
    ("COMMON_STOCK", "pass"),  # underscore is not a letter or digit: a word boundary
    ("COMMONS", "title_no_common"),  # COMMON has no optional S
    ("COMMON1 STOCK", "title_no_common"),  # a digit is not a boundary
    ("SERIES A PREFERRED STOCK", "title_no_common"),
    ("ORDINARY SHARES", "title_no_common"),
    ("", "blank_security_title"),
    (None, "blank_security_title"),
])  # fmt: skip
def test_title_whole_word_known_answers(title, want):
    assert title_class(title) == want


@pytest.mark.parametrize("soi, bus, want_or, want_soi_first", [
    ("DE", "X0", "pass", "pass"),
    ("E9", "CA", "pass", "non_us_domicile"),  # foreign incorporation, US business address
    ("", "NY", "pass", "pass"),
    ("", "X0", "blank_domicile", "non_us_domicile"),
    ("E9", "", "blank_domicile", "non_us_domicile"),
    ("", "", "blank_domicile", "blank_domicile"),
    ("PR", "PR", "non_us_domicile", "non_us_domicile"),  # a territory is not a state or DC
    ("dc", "K3", "pass", "pass"),
    ("E9", "K3", "non_us_domicile", "non_us_domicile"),
])  # fmt: skip
def test_domicile_or_rule_and_soi_first_sensitivity(soi, bus, want_or, want_soi_first):
    assert issuer(soi=soi, bus=bus, rule="or") == want_or
    assert issuer(soi=soi, bus=bus, rule="soi_first") == want_soi_first


@pytest.mark.parametrize("kw, want", [
    (dict(sic="6770"), "excluded_sic"),
    (dict(sic=6189), "excluded_sic"),
    (dict(sic="6792"), "excluded_sic"),
    (dict(sic=6795.0), "excluded_sic"),
    (dict(sic="6798"), "pass"),  # REITs are not on the list
    (dict(sic=""), "blank_sic"),
    (dict(sic="n/a"), "blank_sic"),
    (dict(entity_type="other"), "not_operating"),
    (dict(entity_type=""), "blank_entity_type"),
    (dict(entity_type="", soi="", bus="", sic=None), "no_submissions_record"),
    (dict(entity_type="other", soi="E9", bus="K3", sic="6770"), "not_operating"),  # first fail
])  # fmt: skip
def test_issuer_fields_known_answers(kw, want):
    assert issuer(**kw) == want


def test_classify_frame_counts_and_fail_closed():
    rows = pd.DataFrame({
        "security_title": ["COMMON STOCK", "COMMON STOCK WARRANTS", "COMMON STOCK",
                           "COMMON STOCK", "COMMON STOCK", None],
        "entityType": ["operating", "operating", "operating", "other", "operating", "operating"],
        "stateOfIncorporation": ["DE", "DE", "E9", "DE", "", "DE"],
        "business_stateOrCountry": ["NY", "NY", "CA", "NY", "", "NY"],
        "sic": ["3674", "3674", "2834", "3674", "6770", "3674"],
    }, index=[10, 11, 12, 13, 14, 15])  # fmt: skip
    out = a4_classify(rows)
    assert out.index.tolist() == rows.index.tolist()
    assert out["a4_pass"].tolist() == [True, False, True, False, False, False]
    assert a4_classify(rows, "soi_first")["a4_class"][12] == "non_us_domicile"
    counts = a4_transaction_counts(rows)
    assert counts["or"]["transactions_in"] == 6 and counts["or"]["transactions_pass"] == 2
    assert counts["soi_first"]["transactions_pass"] == 1
    by_or = {k: v for k, v in counts["or"]["by_class"].items() if v}
    assert by_or == dict(title_excluded_word=1, not_operating=1, blank_domicile=1,
                         blank_security_title=1)  # fmt: skip
    with pytest.raises(ValueError, match="missing columns"):
        a4_classify(rows.drop(columns="sic"))
    with pytest.raises(ValueError, match="unknown A4 rule"):
        a4_classify(rows, "soi")
