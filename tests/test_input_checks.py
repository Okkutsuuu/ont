"""Loader refusals added with the research tools. SYNTHETIC data only."""

from datetime import date

import pandas as pd
import pytest

from engine.guards import GUARDS
from engine.observations import ExclusionsError, load_exclusions
from engine.prices import (
    CorporateActionsError,
    PriceTableError,
    load_corporate_actions,
    load_prices,
)
from tests.synth import bars

LEAD = GUARDS["insider_cluster"]
MON, SAT, HOLIDAY = date(2014, 3, 3), date(2014, 3, 8), date(2014, 7, 4)


def _csv(df):
    return df.to_csv(index=False).encode()


@pytest.mark.parametrize("day", [SAT, HOLIDAY])
def test_a_bar_on_a_closed_day_is_refused(day):
    with pytest.raises(PriceTableError, match="1 rows dated on a day that is not"):
        load_prices(_csv(bars("A", [MON, day], 10.0)), "p.csv", LEAD)


def test_ambiguous_headers_are_refused():
    text = _csv(bars("A", [MON], 10.0)).decode().replace("volume", "close", 1)
    with pytest.raises(PriceTableError, match="ambiguous"):
        load_prices(text.encode(), "p.csv", LEAD)
    with pytest.raises(CorporateActionsError, match="ambiguous"):
        load_corporate_actions(b"symbol,date,action,value,value\nA,2014-03-03,split,2,3\n",
                               "c.csv", LEAD)  # fmt: skip


def _actions(*rows):
    return _csv(pd.DataFrame(rows, columns=["symbol", "date", "action", "value"]))


@pytest.mark.parametrize("action", ["split", "dividend"])
def test_an_action_the_walk_would_never_reach_is_refused(action):
    with pytest.raises(CorporateActionsError, match="not an NYSE session"):
        load_corporate_actions(_actions(("A", SAT, action, 2.0)), "c.csv", LEAD)


def test_a_delisting_may_fall_on_a_closed_day():
    assert len(load_corporate_actions(_actions(("A", SAT, "delist", 0.0)), "c.csv", LEAD)) == 1


def test_a_repeated_split_is_refused_and_two_dividends_are_not():
    with pytest.raises(CorporateActionsError, match="1 repeated split"):
        load_corporate_actions(_actions(*[("A", MON, "split", 2.0)] * 2), "c.csv", LEAD)
    two = _actions(("A", MON, "dividend", 0.1), ("A", MON, "dividend", 1.0))
    assert len(load_corporate_actions(two, "c.csv", LEAD)) == 2


@pytest.mark.parametrize("row", [
    ("sec_form4", "bad", "2014-01-02"), ("sec_form4", "", "2014-01-02"),
    ("sec_form4", "2014-01-03", "2014-01-02"), ("", "2014-01-02", "2014-01-03"),
])  # fmt: skip
def test_an_exclusion_that_would_exclude_nothing_is_refused(row):
    table = pd.DataFrame([(*row, "outage")], columns=["source", "start", "end", "reason"])
    with pytest.raises(ExclusionsError):
        load_exclusions(_csv(table), "x.csv")
