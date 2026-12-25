"""Company figures, earnings dates and short interest: nothing may count before it was public.
No network: every company, filing and number below is invented."""

import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from agent import blind, filings, outside, tools
from agent.workspace import Workspace
from engine.calendar import ET, nyse
from engine.ideas import IdeaError, check_params, signals
from engine.prices import PriceHistory
from tests.test_team import fetched, web

ENDS = [date(y, m, d) for y in (2023, 2024, 2025)
        for m, d in ((3, 31), (6, 30), (9, 30), (12, 31))]  # fmt: skip
SALES = [100, 110, 120, 150, 110, 121, 150, 180, 121, 130, 165, 171]
REVENUE = "RevenueFromContractWithCustomerExcludingAssessedTax"
CASH = "NetCashProvidedByUsedInOperatingActivities"
SHARES = "WeightedAverageNumberOfDilutedSharesOutstanding"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRM_ENGINE_HOME", str(tmp_path))
    return tmp_path


class Books:
    """An invented company's filings in the shape of the SEC's company facts."""

    def __init__(self):
        self.gaap = {}

    def add(self, tag, start, end, value, filing, filed, form="10-Q"):
        unit = "shares" if tag == SHARES else "USD"
        row = dict(end=str(end), val=value, accn=filing, form=form, filed=str(filed))
        rows = self.gaap.setdefault(tag, {"units": {unit: []}})["units"][unit]
        rows.append(row | (dict(start=str(start)) if start else {}))

    @classmethod
    def usual(cls):
        """Three years as companies really file: quarters in the 10-Q, cash flow and the fourth
        quarter only for the year so far, each next to the same period a year earlier."""
        me = cls()
        for i, end in enumerate(ENDS):
            filed, year = end + timedelta(days=60 if i % 4 == 3 else 35), date(end.year, 1, 1)
            for back in (0, 4) if i >= 4 else (0,):
                k, first = i - back, year.replace(year=year.year - back // 4)
                so_far = sum(SALES[k - k % 4 : k + 1])
                form = "10-K" if i % 4 == 3 else "10-Q"
                note = (f"f{i:02}", filed, form)
                if i % 4 < 3:
                    begin = date(ENDS[k].year, ENDS[k].month - 2, 1)
                    me.add(REVENUE, begin, ENDS[k], SALES[k], *note)
                if i % 4:
                    me.add(REVENUE, first, ENDS[k], so_far, *note)
                me.add(CASH, first, ENDS[k], so_far * 0.2, *note)
                me.add("NetIncomeLoss", first, ENDS[k], so_far * 0.1, *note)
            me.add("InventoryNet", None, end, 50 + i, f"f{i:02}", filed)
            me.add("Assets", None, end, 1000, f"f{i:02}", filed)
        return me

    def measure(self, name):
        t = filings.figures(self.gaap)
        return t[t["measure"] == name].set_index("observed_on")


# --- company figures -----------------------------------------------------------------------------


def test_sales_growth_for_every_quarter_and_from_the_day_it_was_filed():
    got = Books.usual().measure("sales_growth")
    assert list(got.index) == [str(d) for d in ENDS[4:]]
    want = [SALES[i] / SALES[i - 4] - 1 for i in range(4, 12)]
    assert list(got["value"]) == pytest.approx(want)  # fourth quarters by taking nine months off
    # filed on 5 May 2024, a day without a time: known at 22:00 in New York
    assert got["known_at"].iloc[0] == "2024-05-06T02:00:00+00:00"


def test_the_other_figures():
    books = Books.usual()
    cash = books.measure("cash_vs_profit")
    assert list(cash["value"]) == pytest.approx([x * 0.1 / 1000 for x in SALES])
    stock = books.measure("inventory_vs_sales")
    assert stock["value"].iloc[0] == pytest.approx(54 / 50 - 1.10)
    assert books.measure("margin_change").empty and books.measure("share_change").empty
    for i, end in enumerate(ENDS):  # operating profit: 10% of sales, then 12%
        if i % 4 < 3:
            begin = date(end.year, end.month - 2, 1)
            books.add("OperatingIncomeLoss", begin, end, SALES[i] * (0.10 if i < 4 else 0.12),
                      f"f{i:02}", end + timedelta(days=35))  # fmt: skip
    assert books.measure("margin_change").loc["2024-03-31", "value"] == pytest.approx(0.02)
    assert books.measure("margin_change").loc["2025-03-31", "value"] == pytest.approx(0)


def test_a_later_correction_does_not_reach_the_past():
    books = Books.usual()
    before = books.measure("sales_growth")["value"].copy()
    # in 2026 the company says 2024 was much worse, and files the first quarter of 2024 again
    late = date(2026, 5, 1)
    books.add(REVENUE, date(2024, 1, 1), ENDS[4], 10, "f90", late, "10-K/A")
    books.add(REVENUE, date(2025, 10, 1), date(2025, 12, 31), 1, "f90", late, "10-K/A")
    pd.testing.assert_series_equal(books.measure("sales_growth")["value"], before)


def test_a_correction_counts_once_it_is_filed():
    books = Books.usual()
    books.add(REVENUE, date(2024, 1, 1), ENDS[4], 60, "f05b", date(2024, 9, 1), "10-Q/A")
    # the next year's filing repeats the first number: what it says itself comes last
    assert books.measure("sales_growth").loc["2025-03-31", "value"] == pytest.approx(121 / 110 - 1)
    for r in books.gaap[REVENUE]["units"]["USD"]:
        if r["accn"] == "f08" and r["end"] == "2024-03-31":
            r["val"] = 60
    assert books.measure("sales_growth").loc["2025-03-31", "value"] == pytest.approx(121 / 60 - 1)
    assert books.measure("sales_growth").loc["2024-03-31", "value"] == pytest.approx(0.1)


def test_old_quarters_repeated_in_a_new_filing_are_not_new_readings():
    books = Books()  # the first filing on record shows a year earlier too
    for year in (2023, 2024):
        books.add(REVENUE, date(year, 1, 1), date(year, 3, 31), year, "a", date(2024, 5, 5))
    got = books.measure("sales_growth")
    assert list(got.index) == ["2024-03-31"]


def test_shares_are_compared_inside_one_filing_because_of_splits():
    books = Books()
    quarter = lambda y: (date(y, 1, 1), date(y, 3, 31))  # noqa: E731
    books.add(SHARES, *quarter(2023), 100, "a", date(2023, 5, 5))
    books.add(SHARES, *quarter(2024), 392, "b", date(2024, 5, 5))  # after a split of 4 for 1
    assert books.measure("share_change").empty
    books.add(SHARES, *quarter(2023), 400, "b", date(2024, 5, 5))
    assert list(books.measure("share_change")["value"]) == pytest.approx([-0.02])


def test_quarters_of_different_length_are_not_compared():
    books = Books()
    books.add(REVENUE, date(2023, 1, 1), date(2023, 4, 22), 160, "a", date(2023, 5, 20))
    books.add(REVENUE, date(2024, 1, 28), date(2024, 4, 20), 120, "b", date(2024, 5, 20))
    assert books.measure("sales_growth").empty  # sixteen weeks against twelve


TICKERS = {str(i): dict(cik_str=n, ticker=t, title=t) for i, (n, t) in
           enumerate(((77, "AAA"), (78, "NOPE")))}  # fmt: skip


def sec(monkeypatch, pages):
    monkeypatch.setenv("SEC_USER_AGENT", "Test Person")
    return web({"company_tickers.json": TICKERS} | pages, monkeypatch)


def test_figures_become_a_series_and_a_company_without_them_is_left_out(home, monkeypatch):
    sec(monkeypatch, {"companyfacts/CIK0000000077": {"facts": {"us-gaap": Books.usual().gaap}}})
    fetch = tools.TOOLS["fetch_series"]
    items = {"AAA": "AAA", "NOPE": "NOPE", "GONE": "GONE"}
    got = fetch("growth", "company_figures", items, "2024-06-01", "sales_growth")
    assert got["status"] == "ready" and got["no_readings_for"] == ["NOPE", "GONE"]
    assert "no readings for NOPE, GONE" in got["series"]["notes"][1]
    table = Workspace().load_series("growth")[0]
    assert set(table["symbol"]) == {"AAA"} and table["observed_on"].min() == "2024-06-30"
    alone = fetch("none", "company_figures", {"GONE": "GONE"}, "2024-06-01", "sales_growth")
    assert "no readings for ['GONE']" in alone["error"]
    assert "measure must be" in fetch("x", "company_figures", items, "2024-06-01")["error"]
    many = {f"A{chr(65 + i // 26)}{chr(65 + i % 26)}": "Page" for i in range(21)}
    assert "1 to 20" in fetch("x", "wikipedia_views", many, "2024-06-01")["error"]


# --- earnings dates ------------------------------------------------------------------------------


def _listed(rows):
    names = ("form", "items", "filingDate", "acceptanceDateTime", "accessionNumber")
    return {n: [r[i] for r in rows] for i, n in enumerate(names)}


def test_earnings_dates_read_old_files_and_keep_the_minute(home, monkeypatch):
    recent = _listed([
        ("8-K", "2.02,9.01", "2026-02-05", "2026-02-04T23:05:00.000Z", "n1"),  # 18:05, dated later
        ("8-K", "5.02", "2026-01-20", "2026-01-20T21:00:00.000Z", "n2"),  # a new director
        ("8-K/A", "2.02", "2026-02-09", "2026-02-09T21:00:00.000Z", "n3"),
        ("10-Q", "", "2026-02-10", "2026-02-10T21:00:00.000Z", "n4")])  # fmt: skip
    old = _listed([("8-K", "2.02", "2025-11-04", "2025-11-04T00:00:00.000Z", "o1"),  # no time
                   ("8-K", "2.02", "2025-08-04", "2025-08-04T12:01:02.000Z", "o2"),
                   ("8-K", "12", "2004-01-04", "2004-01-04T12:00:00.000Z", "o3")])  # fmt: skip
    files = [dict(name=f"CIK0000000077-submissions-00{n}.json", filingTo=to)
             for n, to in ((1, "2025-11-30"), (2, "2003-01-01"))]  # fmt: skip
    _, asked = sec(monkeypatch, {
        "submissions/CIK0000000077.json": {"filings": dict(recent=recent, files=files)},
        "submissions-001.json": old})  # fmt: skip
    t = fetched("earnings_dates", "AAA", start="2025-01-01")
    assert [str(x)[:16] for x in t["known_at"]] == [
        "2025-08-04 12:01", "2025-11-05 03:00", "2026-02-04 23:05"]  # fmt: skip
    assert list(t["observed_on"]) == ["2025-08-04", "2025-11-04", "2026-02-04"]
    assert set(t["value"]) == {1} and not any("submissions-002" in u for u, _ in asked)


def _prices(moves, start=date(2024, 1, 2)):
    days = nyse().sessions_between(start, start + timedelta(days=900))[: len(moves)]
    close = 100 * np.cumprod(1 + np.asarray(moves))
    return days, PriceHistory(pd.DataFrame(dict(
        symbol="AAA", date=[str(d) for d in days], open=close, high=close, low=close,
        close=close, volume=1e6)))  # fmt: skip


def _reports(*times):
    return pd.DataFrame(dict(series="e", symbol="AAA", known_at=pd.to_datetime(list(times)),
                             observed_on=[str(t.date()) for t in times], value=1.0))  # fmt: skip


def _found(idea, history, reports, **params):
    p = check_params(idea, dict(series="e") | params)
    return signals(idea, p, history, ["AAA"], readings=reports)


def _at(day, hour):
    return datetime(day.year, day.month, day.day, hour, tzinfo=ET).astimezone(UTC)


def test_the_first_close_after_a_report_is_its_reaction():
    moves = [0.01, -0.01] * 50
    moves[80] = 0.08
    days, history = _prices(moves)
    for report in (_at(days[79], 17), _at(days[80], 7), _at(days[80], 11)):
        (s,) = _found("earnings_move", history, _reports(report))
        assert s["release_at"] == nyse().close_at(days[80])  # known then, bought the next day
        assert s["cluster_value_usd"] == pytest.approx(8, rel=0.1)
    # reported before the close of the day before, or only after the jump: the jump is no answer
    for report in (_at(days[79], 11), _at(days[80], 16), _at(days[80], 20)):
        assert _found("earnings_move", history, _reports(report)) == []
    assert _found("earnings_move", history, _reports(_at(days[79], 17)), direction=-1) == []
    assert _found("earnings_move", history, _reports(_at(days[-1], 17))) == []  # not traded yet


def test_a_reaction_never_uses_later_prices():
    rng = np.random.default_rng(3)
    moves = rng.normal(0, 0.02, 300)
    days, history = _prices(moves)
    reports = _reports(*[_at(days[i], 17) for i in range(62, 299, 20)])
    whole = _found("earnings_move", history, reports, min_move=0.5)
    assert len(whole) > 2
    for s in whole:
        n = days.index(s["release_at"].astimezone(ET).date()) + 1
        known = reports[reports["known_at"] <= s["release_at"]]
        assert _found("earnings_move", _prices(moves[:n])[1], known, min_move=0.5)[-1] == s


def test_a_drop_counts_only_when_no_report_explains_it():
    moves = [0.001] * 120
    moves[100] = -0.15
    days, history = _prices(moves)
    early = _at(days[60], 17)
    (s,) = _found("drop_without_news", history, _reports(early))
    assert s["release_at"] == nyse().close_at(days[100])
    for i, hour in ((99, 17), (100, 9), (95, 11)):
        assert _found("drop_without_news", history, _reports(early, _at(days[i], hour))) == []
    # a report after the signal was not known then, so it changes nothing
    assert len(_found("drop_without_news", history, _reports(early, _at(days[100], 17)))) == 1
    # no report for half a year: the list has a gap, and "no news" cannot be said
    old = _at(days[0] - timedelta(days=40), 17)
    assert _found("drop_without_news", history, _reports(old)) == []


def test_earnings_ideas_refuse_other_series():
    _, history = _prices([0.01] * 5)
    wrong = _reports(_at(date(2024, 1, 3), 9)).assign(value=0.4)
    for idea in ("earnings_move", "drop_without_news"):
        with pytest.raises(IdeaError, match="earnings_dates"):
            _found(idea, history, wrong)
        with pytest.raises(IdeaError, match="earnings_dates"):
            signals(idea, check_params(idea, dict(series="e")), history, ["AAA"])
    with pytest.raises(IdeaError, match="direction"):
        check_params("earnings_move", dict(series="e", direction=0))


def test_an_earnings_idea_runs_end_to_end_and_shows_in_blind_facts(home):
    tools.TOOLS["demo_dataset"]()
    ws = Workspace()
    d = ws.load_dataset("demo")
    days = [x.astype(object) for x in d.history.series("DEMOA").dates]
    rows = [
        dict(symbol=s, observed_on=str(days[i]), known_at=_at(days[i], 17).isoformat(), value=1.0)
        for s in ("DEMOA", "DEMOB")
        for i in range(30, len(days), 63)
    ]
    ws.save_series("reports", pd.DataFrame(rows), source="earnings_dates", notes=["Made up."],
                   synthetic=True)  # fmt: skip
    got = tools.TOOLS["test_idea"]("demo", "earnings_move", params=dict(series="reports",
                                                                        min_move=0.5))  # fmt: skip
    assert got["signals"]["total"] > 5 and "Made up." in got["data_notes"], got
    readings = {"reports": ws.load_series("reports")}
    seen = blind.facts(d, readings, "DEMOA", days[30 + 63 * 5 + 10])
    assert 10 <= seen["days_since_its_last_earnings_report"] <= 20
    json.dumps(seen)


# --- short interest ------------------------------------------------------------------------------

HEAD = ("accountingYearMonthNumber|symbolCode|issueName|issuerServicesGroupExchangeCode|"
        "marketClassCode|currentShortPositionQuantity|previousShortPositionQuantity|"
        "stockSplitFlag|averageDailyVolumeQuantity|daysToCoverQuantity|revisionFlag|"
        "changePercent|changePreviousNumber|settlementDate")  # fmt: skip


def _short_file(url, quoted):
    day = url[-12:-4]
    rows = [f"{day}|BRKB|Name, with a comma|A|NYSE|300|200||100|3.00||50|100|x",
            f"{day}|NA|Nano|A|NNM|50|0||0|999.99||0|50|x",
            f"{day}|SPLT|Split Co|A|NYSE|400|100|S|100|4.00||300|300|x"]  # fmt: skip
    lines = [HEAD, *rows]
    if quoted:
        lines = ["|".join(f'"{x}"' for x in line.split("|")) for line in lines]
    return "\r\n".join(lines).encode()


@pytest.mark.parametrize("quoted", [True, False])
def test_short_interest_waits_for_publication(home, monkeypatch, quoted):
    pages = {"shrt20260130": 403, "biweekly/shrt": lambda url: _short_file(url, quoted)}
    _, asked = web(pages, monkeypatch)
    refused = tools.TOOLS["fetch_series"]("bad", "short_interest", {"BRK.B": "BRK.B"},
                                          "2026-01-05", "days_to_cover")  # fmt: skip
    assert "no answer for the report of 2026-01-30" in refused["error"]
    del pages["shrt20260130"]
    items = {s: s for s in ("BRK.B", "NA", "SPLT", "ZZZ")}
    asked.clear()
    got = tools.TOOLS["fetch_series"]("d", "short_interest", items, "2026-01-05", "days_to_cover")
    assert got["no_readings_for"] == ["NA", "ZZZ"], got  # nobody traded NA, ZZZ is not listed
    t = Workspace().load_series("d")[0]
    one = t[t["symbol"] == "BRK.B"]
    assert set(one["value"]) == {3} and set(t[t["symbol"] == "SPLT"]["value"]) == {4}
    assert list(one["observed_on"][:2]) == ["2026-01-15", "2026-01-30"]
    # counted Thursday 15 January; Monday the 19th is a holiday; nine trading days: the 29th
    assert str(one["known_at"].iloc[0]) == "2026-01-29 23:00:00+00:00"
    assert len(asked) == len({u for u, _ in asked})  # one download for all stocks
    got = tools.TOOLS["fetch_series"]("c", "short_interest", items, "2026-01-05",
                                      "change_from_last_report")  # fmt: skip
    assert got["no_readings_for"] == ["NA", "SPLT", "ZZZ"]  # not compared across a split
    assert set(Workspace().load_series("c")[0]["value"]) == {0.5}


def test_the_newest_report_may_be_late(home, monkeypatch):
    class Kept:
        def table(self, file, load):
            return load()

    late = {"shrt20261215": 403, "biweekly/shrt": lambda url: _short_file(url, True)}
    f = outside.Fetch(web(late)[0], Kept(), date(2026, 12, 31), "days_to_cover")
    got = filings.short_interest(f, "BRK.B", "BRK.B", date(2026, 11, 1))
    assert list(got["observed_on"]) == ["2026-11-13", "2026-11-30"]


def test_our_date_is_never_before_finras_own():
    """FINRA's published timetable for the end of 2026."""
    for counted, out in (("2026-11-13", "2026-11-24"), ("2026-11-30", "2026-12-09"),
                         ("2026-12-15", "2026-12-24"), ("2026-12-31", "2027-01-12")):  # fmt: skip
        day = date.fromisoformat(counted)
        assert filings.settlement_days(day, day) == [day]
        ours = nyse().offset(day, filings.SHORT_INTEREST_SESSIONS)
        assert date.fromisoformat(out) < ours


def test_every_source_says_what_an_agent_needs():
    got = tools.TOOLS["list_sources"]()
    assert set(got["company_figures_measures"]) == set(filings.FIGURES)
    assert got["sources"]["short_interest"]["most_stocks"] == outside.MAX_TICKERS
    assert got["sources"]["satellite"]["most_stocks"] == 20
