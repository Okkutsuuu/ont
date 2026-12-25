"""Dev/holdout guards refuse, and their messages never carry row values (SYNTHETIC rows)."""

from datetime import date

import pandas as pd
import pytest

from engine.guards import GUARDS, GuardError, check_dates, check_signals, guard_for

LEAD = GUARDS["insider_cluster"]
SECRETS = ["ZZPOISON", "987654.32", "evt-secret-77", "2021-07-15", "2021-06-01", "2021-03-03"]


def _assert_clean(err):
    text = str(err) + repr(err.args)
    for s in SECRETS:
        assert s not in text
    assert err.__cause__ is None


def test_the_dates():
    assert (LEAD.dev_cut, LEAD.exit_cap) == (date(2021, 3, 2), date(2021, 5, 31))
    fb = GUARDS["ear_drift"]
    assert (fb.dev_cut, fb.exit_cap) == (date(2020, 11, 23), date(2021, 2, 27))
    with pytest.raises(GuardError):
        guard_for("unregistered_hypothesis")


def test_signal_after_dev_cut_refused_without_values():
    ok = pd.to_datetime(pd.Series(["2014-02-21T17:35:40Z", "2021-03-03T04:59:59Z"]), utc=True)
    check_signals(ok, LEAD)  # 2021-03-02 23:59:59 ET is still inside the cut
    bad = pd.to_datetime(pd.Series(["2014-02-21T17:35:40Z", "2021-03-03T05:00:00Z"]), utc=True)
    with pytest.raises(GuardError, match="1 of 2 signal rows") as e:
        check_signals(bad, LEAD)  # 2021-03-03 00:00 ET is after the cut
    _assert_clean(e.value)


def test_signal_window_label_and_missing_time_refused():
    t = pd.to_datetime(pd.Series(["2014-02-21T17:35:40Z"] * 2), utc=True)
    with pytest.raises(GuardError, match="1 of 2 signal rows are not labelled"):
        check_signals(t, LEAD, window=pd.Series(["dev", "holdout"]))
    with pytest.raises(GuardError, match="no parseable release time"):
        check_signals(pd.to_datetime(pd.Series(["2014-02-21T17:35:40Z", None]), utc=True), LEAD)


def test_price_row_after_exit_cap_refused_without_values():
    prices = pd.DataFrame(
        {"date": ["2021-05-28", "2021-05-31", "2021-06-01", "2021-07-15"],
         "symbol": ["ZZPOISON"] * 4, "close": [1.0, 2.0, 987654.32, 3.0]}
    )  # fmt: skip
    check_dates(prices["date"].iloc[:2], LEAD, "price")  # exit_cap itself is allowed
    with pytest.raises(GuardError, match="2 of 4 price rows") as e:
        check_dates(prices["date"], LEAD, "price")
    _assert_clean(e.value)
