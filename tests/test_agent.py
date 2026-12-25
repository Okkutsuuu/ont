"""Agent tools, public-data client and dashboard. No network: every answer below is invented."""

import asyncio
import io
import json
import os
import shutil
import urllib.request
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from agent import tools
from agent.__main__ import main as cli
from agent.public_data import DataError, PublicData, RateLimited, _NoRedirect
from agent.workspace import Workspace, WorkspaceError
from engine.snapshot import SnapshotError
from tests.synth import bars, sessions

KEY, WHO = "k3y-not-real", "Test Person test at example"
NOW = datetime(2026, 12, 23, 20, 0, tzinfo=UTC)  # 15:00 in New York: the market is open


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRM_ENGINE_HOME", str(tmp_path))
    monkeypatch.setenv("TWELVEDATA_API_KEY", KEY)
    monkeypatch.setenv("SEC_USER_AGENT", WHO)
    return tmp_path


@pytest.fixture(scope="module")
def demo_home(tmp_path_factory):
    """One demo folder with two saved tests; read-only for the tests that share it."""
    folder = tmp_path_factory.mktemp("demo")
    with pytest.MonkeyPatch.context() as m:
        m.setenv("FIRM_ENGINE_HOME", str(folder))
        assert cli(["demo"]) == 0
    return folder


class Web:
    """A fake internet: address part -> body or status."""

    def __init__(self, pages):
        self.pages, self.asked = pages, []

    def __call__(self, url, headers):
        self.asked.append((url, headers))
        for part, body in self.pages.items():
            if part in url:
                body = body(url) if callable(body) else body
                if isinstance(body, int):
                    return body, b""
                return 200, body if isinstance(body, bytes) else json.dumps(body).encode()
        return 404, b""


def client(pages):
    web = Web(pages)
    return PublicData(web, sleep=lambda s: None, now=lambda: NOW), web


def _bar(day, close="10.5"):
    return dict(datetime=day, open="10", high="11", low="9", close=close, volume="1000")


FORM4 = """<ownershipDocument><issuer><issuerCik>0000000077</issuerCik></issuer>
<reportingOwner><reportingOwnerId><rptOwnerCik>0000000501</rptOwnerCik></reportingOwnerId>
<reportingOwnerRelationship><isDirector>true</isDirector></reportingOwnerRelationship>
</reportingOwner><nonDerivativeTable>%s</nonDerivativeTable></ownershipDocument>"""
TRADE = """<nonDerivativeTransaction><transactionDate><value>2026-10-05</value></transactionDate>
<transactionCoding><transactionCode>%s</transactionCode></transactionCoding><transactionAmounts>
<transactionShares><value>100</value></transactionShares><transactionPricePerShare>%s
</transactionPricePerShare><transactionAcquiredDisposedCode><value>%s</value>
</transactionAcquiredDisposedCode></transactionAmounts></nonDerivativeTransaction>"""
PRICED = "<value>12.5</value>"
TICKERS = {"0": dict(cik_str=77, ticker="TST", title="Test Co")}
FILINGS = {"filings": {"recent": dict(
    form=["4", "4/A", "8-K", "4"], filingDate=["2026-10-06"] * 3 + ["2020-01-02"],
    accessionNumber=["0000-26-000001", "x", "x", "0000-20-000001"],
    acceptanceDateTime=["2026-10-06T18:30:00.000Z"] * 4,
    primaryDocument=["xslF345X05/form4.xml", "a.xml", "b.htm", "old.xml"])}}  # fmt: skip


def _quarter_zip():
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("SUBMISSION.tsv", "ACCESSION_NUMBER\tFILING_DATE\tDOCUMENT_TYPE\tISSUERCIK\n"
                   "a1\t05-MAR-2026\t4\t0000000077\na2\t06-MAR-2026\t4/A\t0000000077\n"
                   "a3\t06-MAR-2026\t4\t0000000099\n")  # fmt: skip
        z.writestr("REPORTINGOWNER.tsv", "ACCESSION_NUMBER\tRPTOWNERCIK\tRPTOWNER_RELATIONSHIP\n"
                   "a1\t0000000501\tDirector\na1\t0000000502\tOfficer\na2\t501\tDirector\n"
                   "a3\t503\tDirector\n")  # fmt: skip
        z.writestr("NONDERIV_TRANS.tsv", "ACCESSION_NUMBER\tTRANS_DATE\tTRANS_CODE\tTRANS_SHARES\t"
                   "TRANS_PRICEPERSHARE\tTRANS_ACQUIRED_DISP_CD\n"
                   "a1\t04-MAR-2026\tP\t1000\t20\tA\na1\t04-MAR-2026\tS\t500\t21\tD\n"
                   "a1\t04-MAR-2026\tP\t10\t\tA\na2\t04-MAR-2026\tP\t7\t7\tA\n"
                   "a3\t04-MAR-2026\tP\t5\t5\tA\n")  # fmt: skip
    return out.getvalue()


SEC = {
    "company_tickers.json": TICKERS,
    "submissions/CIK0000000077.json": FILINGS,
    "/Archives/edgar/data/77/000026000001/form4.xml": (
        FORM4 % (TRADE % ("P", PRICED, "A") + TRADE % ("S", PRICED, "D"))).encode(),
    "/insider-transactions-data-sets/2026q1_form345.zip": _quarter_zip(),
    "sec-markets-data/insider-transactions-data-sets":
        b'<a href="/files/structureddata/data/insider-transactions-data-sets/2026q1_form345.zip">',
}  # fmt: skip


# --- public data ---------------------------------------------------------------------------------


def test_prices_drop_the_unfinished_bar_and_closed_days(home):
    values = [_bar("2026-12-19"), _bar("2026-12-21"), _bar("2026-12-22"), _bar("2026-12-23")]
    data, web = client({"time_series": dict(status="ok", values=values)})
    got = data.daily_prices("brk.b", date(2026, 12, 1))
    assert list(got["date"]) == ["2026-12-21", "2026-12-22"]  # Saturday and today's open bar gone
    url, headers = web.asked[0]
    assert KEY not in url and headers == {"Authorization": f"apikey {KEY}"}
    assert "symbol=BRK.B" in url and "adjust=splits" in url


@pytest.mark.parametrize(("page", "kind"), [
    (429, RateLimited), (dict(status="error", code=429, message="x"), RateLimited),
    (dict(status="error", code=401, message=KEY), DataError), (302, DataError), (500, DataError),
    (b"<html>", DataError), (dict(status="ok", values=[]), DataError),
])  # fmt: skip
def test_a_failed_download_says_so_without_the_key(home, page, kind):
    data, _ = client({"time_series": page})
    with pytest.raises(kind) as e:
        data.daily_prices("TST", date(2026, 1, 1))
    assert KEY not in str(e.value) and "http" not in str(e.value)


def test_only_listed_hosts_and_no_redirects(home):
    data, web = client({})
    for url in (
        "https://example.org/x",
        "http://www.sec.gov/x",
        "https://www.sec.gov.evil.example/",
    ):
        with pytest.raises(DataError, match="host not allowed"):
            data._get(url, {}, "x")
    assert not web.asked
    req = urllib.request.Request("https://www.sec.gov/x")
    assert _NoRedirect().redirect_request(req, None, 302, "", {}, "https://example.org") is None
    with pytest.raises(DataError):
        data.daily_prices("../etc", date(2026, 1, 1))


def test_without_a_key_or_contact_nothing_is_asked(home, monkeypatch):
    monkeypatch.delenv("TWELVEDATA_API_KEY")
    monkeypatch.setenv("SEC_USER_AGENT", " ")
    data, web = client(SEC)
    with pytest.raises(DataError, match="TWELVEDATA_API_KEY"):
        data.daily_prices("TST", date(2026, 1, 1))
    with pytest.raises(DataError, match="SEC_USER_AGENT"):
        data.company("TST")
    assert not web.asked


def test_insider_purchases_from_single_filings(home):
    data, web = client(SEC)
    table, info = data.insider_purchases("TST", date(2026, 7, 1))
    (row,) = table.to_dict("records")  # the sale, the amendment and the old filing are left out
    assert row["value_usd"] == 1250.0 and row["owner"] == "501" and row["role"] == "director"
    assert row["accepted_at"] == "2026-10-06T14:30:00-04:00"  # the SEC writes UTC
    assert info["filings_read"] == 1 and info["filings_not_read"] == 0
    assert all(h["User-Agent"] == WHO for _, h in web.asked)


@pytest.mark.parametrize("xml", [
    b"<!DOCTYPE x [<!ENTITY a 'b'>]><ownershipDocument/>", b"<broken", FORM4.encode(),
])  # fmt: skip
def test_hostile_broken_or_empty_filings_give_no_purchase(home, xml):
    if xml.startswith(b"<own"):
        xml = (FORM4 % (TRADE % ("P", "<footnoteId/>", "A"))).encode()  # price only in a footnote
    data, _ = client(SEC | {"/Archives/edgar/data/77/000026000001/form4.xml": xml})
    table, _ = data.insider_purchases("TST", date(2026, 7, 1))
    assert table.empty


def test_insider_quarter_file(home):
    data, _ = client(SEC)
    (url,) = data.insider_quarters().values()
    t = data.insider_quarter(url)
    assert t[["cik", "accession", "owner", "value_usd"]].values.tolist() == [
        [77, "a1", "501+502", 20000.0], [99, "a3", "503", 25.0]]  # fmt: skip
    assert t["accepted_at"][0] == "2026-03-05T22:00:00-05:00" and t["trade_date"][0] == "2026-03-04"
    with pytest.raises(DataError, match="documented layout"):
        client({"q1_form345.zip": b"nope"})[0].insider_quarter(url)


def test_company_facts_keep_full_years_and_the_latest_filing(home):
    def fact(start, end, val, filed, form="10-K"):
        return dict(start=start, end=end, val=val, filed=filed, form=form, fp="FY")

    rows = [fact("2024-01-01", "2024-12-31", 5, "2025-02-01"),
            fact("2024-01-01", "2024-12-31", 6, "2026-02-01"),
            fact("2025-01-01", "2025-12-31", 9, "2026-02-01"),
            fact("2025-10-01", "2025-12-31", 2, "2026-02-01"),
            fact("2025-01-01", "2025-12-31", 8, "2026-03-01", "10-Q")]  # fmt: skip
    gaap = {"Revenues": {"units": {"USD": rows}}, "SalesRevenueNet": {"units": {"USD": rows[:1]}}}
    data, _ = client(SEC | {"companyfacts": {"facts": {"us-gaap": gaap}}})
    got = data.company_facts("TST")["facts"]
    assert [(r["year_end"], r["value"]) for r in got["revenue"]] == [
        ("2025-12-31", 9), ("2024-12-31", 6)]  # fmt: skip
    assert got["net_income"] == []


# --- tools ---------------------------------------------------------------------------------------


def _prices(url):
    days = sessions(date(2024, 1, 2), 700)
    return dict(status="ok", values=[_bar(d.isoformat()) for d in days if d < NOW.date()])


def test_fetch_dataset_continues_after_the_request_limit(home, monkeypatch):
    limited = {"left": 2}

    def prices(url):
        limited["left"] -= 1
        return 429 if limited["left"] < 0 else _prices(url)

    data, web = client(SEC | {"time_series": prices})
    monkeypatch.setattr(tools, "_data", data)
    args = dict(name="mine", symbols=["TST", "tst", "ABC"], start="2024-01-02")
    first = tools.fetch_dataset(**args)
    assert first["status"] == "incomplete" and first["files_ready"] == 2
    limited["left"] = 99
    second = tools.fetch_dataset(**args)
    assert second["status"] == "ready" and second["dataset"]["symbols"] == ["ABC", "TST"]
    assert sum("time_series" in u for u, _ in web.asked) == 4  # SPY, TST, refused ABC, ABC
    assert "error" in tools.fetch_dataset(**args)  # a dataset never changes


def test_fetch_dataset_joins_both_insider_sources(home, monkeypatch):
    data, _ = client(SEC | {"time_series": _prices})
    monkeypatch.setattr(tools, "_data", data)
    out = tools.fetch_dataset("ins", ["TST"], start="2024-01-02", insider_purchases=True)
    assert out["status"] == "ready", out
    d = Workspace().load_dataset("ins")
    assert sorted(d.insider_buys["value_usd"]) == [1250.0, 20000.0]
    assert set(d.insider_buys["symbol"]) == {"TST"}


def test_a_filing_in_both_sources_counts_once():
    row = dict.fromkeys(tools.INSIDER_COLUMNS, "x")
    bulk = pd.DataFrame([row | dict(accession="a", accepted_at="bulk"), row | dict(accession="b")])
    one = pd.DataFrame([row | dict(accession="a", accepted_at="single")] * 2)  # two trades in it
    got = tools.merge_filings([bulk], [one])
    assert sorted(got["accession"]) == ["a", "a", "b"] and "bulk" not in set(got["accepted_at"])
    assert tools.merge_filings([], []).empty


def test_every_answer_carries_the_disclaimer_and_mistakes_are_answers(home):
    calls = [("about", {}), ("list_ideas", {}), ("list_datasets", {}), ("list_runs", {}),
             ("get_run", dict(run="../../etc")), ("test_idea", dict(dataset="none", idea="x")),
             ("screen_stocks", dict(dataset="../x", idea="momentum")),
             ("import_dataset", dict(name="x", file="../../etc/passwd")),
             ("fetch_dataset", dict(name="X!", symbols=["A"])),
             ("fetch_dataset", dict(name="x", symbols=["A"], start="soon"))]  # fmt: skip
    for name, args in calls:
        out = tools.TOOLS[name](**args)
        assert "not financial advice" in out["disclaimer"] and "own risk" in out["disclaimer"]
        assert ("error" in out) == bool(args), (name, out)


def test_import_dataset_and_tampering(home):
    file = home / "imports" / "mine.csv"
    Workspace()
    bars("AAA", sessions(date(2020, 1, 2), 300), 20.0).to_csv(file, index=False)
    assert tools.import_dataset("own", "mine.csv")["dataset"]["symbols"] == ["AAA"]
    prices = home / "datasets" / "own" / "prices.csv"
    prices.write_text(prices.read_text().replace("20.0", "21.0", 1))
    with pytest.raises(SnapshotError):
        Workspace().load_dataset("own")
    assert "checksum" in tools.test_idea("own", "momentum")["error"]


def test_demo_runs_are_marked_and_random_prices_show_no_edge(demo_home):
    runs = Workspace(demo_home).runs()
    assert [r["idea"] for r in runs] == ["insider_buying", "breakout"]
    assert all(r["synthetic"] and r["evidence"]["verdict"] == "no_reliable_edge" for r in runs)
    # every configuration tried on these stocks counts, and a repeat does not count twice
    assert [r["evidence"]["configurations_tried"] for r in runs] == [4, 4]


def test_screen_shows_the_evidence_for_exactly_these_settings(demo_home, tmp_path, monkeypatch):
    home = tmp_path / "home"
    shutil.copytree(demo_home, home)
    monkeypatch.setenv("FIRM_ENGINE_HOME", str(home))
    tested = tools.screen_stocks("demo", "insider_buying")
    assert tested["evidence"]["run"].endswith("insider_buying") and tested["synthetic"]
    other = tools.screen_stocks("demo", "insider_buying", params={"hold_days": 21})
    assert other["evidence"]["verdict"] == "untested"
    before = tools.test_idea("demo", "insider_buying")["evidence"]["configurations_tried"]
    assert before == 4  # the same settings again


def test_mcp_server_offers_every_tool(demo_home, monkeypatch):
    from mcp import Client

    from agent.server import WRITES, build

    monkeypatch.setenv("FIRM_ENGINE_HOME", str(demo_home))

    async def talk():
        async with Client(build()) as c:
            listed = (await c.list_tools()).tools
            answer = await c.call_tool("list_runs", {"limit": 1})
            wrong = await c.call_tool("get_run", {"run": "x"})
            return listed, answer, wrong

    listed, answer, wrong = asyncio.run(talk())
    assert {t.name for t in listed} == set(tools.TOOLS)
    assert all(t.description and t.annotations.destructive_hint is False for t in listed)
    assert {t.name for t in listed if not t.annotations.read_only_hint} == WRITES
    got = json.loads(answer.content[0].text)
    assert len(got["runs"]) == 1 and "own risk" in got["disclaimer"]
    assert "not a run id" in wrong.content[0].text


def test_cli_call(home, capsys):
    assert cli(["call", "list_ideas"]) == 0
    assert "insider_buying" in capsys.readouterr().out
    assert cli(["call", "get_run", '{"run": "x"}']) == 1
    assert cli(["call", "get_run", "{"]) == 2 and cli(["call", "get_run", '{"a": 1}']) == 2


def test_check_reports_each_source(home, capsys):
    from agent.__main__ import check

    facts = {"companyfacts": {"facts": {"us-gaap": {}}}}
    names = {"company_tickers.json": {str(i): dict(cik_str=77, ticker=t, title="Test Co")
                                      for i, t in enumerate(("AAPL", "INTC"))}}  # fmt: skip
    data, _ = client(SEC | facts | names | {"time_series": 500})
    assert check(data) == 1
    lines = capsys.readouterr().out.splitlines()
    assert [x.split()[0] for x in lines[:5]] == ["ok"] * 4 + ["FAILED"], lines
    assert len(lines) == 14 and all(x.startswith("FAILED") for x in lines[5:])  # not faked here


def test_names_stay_inside_the_folder(home):
    ws = Workspace()
    for bad in ("../x", "", "A", "a/b", ".x", None):
        with pytest.raises(WorkspaceError):
            ws.load_dataset(bad)
        with pytest.raises(WorkspaceError):
            ws.run_folder(bad)


# --- dashboard -----------------------------------------------------------------------------------


def test_dashboard_shows_a_saved_test_and_an_empty_folder(demo_home, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    app = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")
    monkeypatch.setenv("FIRM_ENGINE_HOME", str(demo_home))
    page = AppTest.from_file(app, default_timeout=30).run()
    assert not page.exception and page.title[0].value == "Insider buying"
    assert "Synthetic demo" in page.warning[0].value
    assert any("not financial advice" in c.value for c in page.caption)
    page.sidebar.radio[0].set_value(Workspace(demo_home).runs()[1]["run"]).run()
    assert not page.exception and page.title[0].value == "Breakout"
    from agent import board as ideas

    picture = "![x](https://example.com/x.png)"
    monkeypatch.setattr(ideas, "board", lambda ws: {"1": dict(
        title=picture, state="proposed", idea="breakout", symbols=["A"], dataset="d", agent="a",
        proposed_at="2026-01-01", why="w", wrong_if="w", checks=[])})  # fmt: skip
    page = AppTest.from_file(app, default_timeout=30).run()
    page.sidebar.button_group[0].set_value("Idea board").run()
    assert not page.exception and page.expander[0].label.startswith(r"\!\[x\]\(https\:")
    monkeypatch.setenv("FIRM_ENGINE_HOME", str(tmp_path))
    empty = AppTest.from_file(app, default_timeout=30).run()
    assert not empty.exception and empty.title[0].value == "No tests yet"


def test_long_and_foreign_searches_do_not_share_a_file():
    from agent.outside import _slug

    long = "a very long search about one company that goes on and on and on for "
    names = {_slug(x) for x in (long + "AAPL", long + "MSFT", "東京", "大阪", "a b", "a_b")}
    assert len(names) == 6


def test_words_from_an_agent_do_not_steer_the_terminal(tmp_path):
    from agent.board import _said
    from agent.workspace import terminal_safe
    from ontivum.plain import wrapped

    bad = "look \x1b]52;c;ZXZpbA==\x07here\x9b2J\r now"
    for clean in (terminal_safe(bad), wrapped(bad)):
        assert not set(clean) & {"\x1b", "\x07", "\x9b", "\r"} and "here" in clean
    assert terminal_safe("\x1b[1;31mred\x1b[0m\n") == "\x1b[1;31mred\x1b[0m\n"
    for text in (bad, "in red \x1b[31m or so"):
        with pytest.raises(WorkspaceError, match="control"):
            _said(text, "title")


def test_ont_home_names_the_data_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("FIRM_ENGINE_HOME", raising=False)
    monkeypatch.setenv("ONT_HOME", str(tmp_path / "mine"))
    assert Workspace().home == tmp_path / "mine"


def test_a_new_data_folder_is_the_persons_own(tmp_path):
    old = os.umask(0)
    try:
        home = Workspace(tmp_path / "new").home
    finally:
        os.umask(old)
    assert home.stat().st_mode & 0o777 == 0o700


def test_only_the_agent_you_talk_with_gets_the_alpaca_keys(tmp_path, monkeypatch):
    from agent import agents

    program = tmp_path / "claude"
    program.write_text("#!/bin/sh\nenv\n")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("ALPACA_PAPER_SECRET_KEY", "madeup")
    assert "ALPACA_" not in agents.run(["claude"], "")[1]
    assert "ALPACA_" in agents.run(["claude"], "", trades=True)[1]
    assert "ALPACA_" not in agents.ask_program(["claude"])[1]


def test_a_data_set_that_unpacks_too_far_is_refused(monkeypatch):
    monkeypatch.setattr("agent.public_data.MAX_UNPACKED", 100)
    monkeypatch.setenv("SEC_USER_AGENT", "Someone")
    data = PublicData()
    monkeypatch.setattr(data, "_get", lambda *_: _quarter_zip())
    with pytest.raises(DataError, match="too large"):
        data.insider_quarter("x")
