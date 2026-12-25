"""Public numbers about the world as dated readings an idea can be tested on.

A reading is (stock, day it describes, moment the public could know it, value). The moment is what
keeps a test honest, so each source below states its own, on the late side when unsure. Readings
are weekly or monthly: daily numbers mostly show the day of the week.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from agent import filings, satellite, tools
from agent.public_data import DataError, NotThere, PublicData, RateLimited, clean_symbol, quote
from agent.tools import Downloads, OutOfTime, tool
from agent.workspace import Workspace, WorkspaceError, check_name
from engine.calendar import ET, nyse
from engine.ideas import READING_COLUMNS

MAX_ITEMS = 20
MAX_TICKERS = tools.MAX_SYMBOLS  # for sources that only need the ticker
PORTWATCH_OPENED = "2023-11-15T00:00:00+00:00"
MAX_CODES = 25


@dataclass(frozen=True)
class Source:
    what: str
    item: str  # what to give for each stock
    first: date
    known: str
    read: Callable[[Fetch, str, object, date], pd.DataFrame]
    measures: tuple[str, ...] = ()
    limits: str = ""
    by_ticker: bool = False  # cheap for a whole list; stocks it does not cover are left out


class Fetch:
    """One fetch_series call: the client, the resumable downloads and today's date."""

    def __init__(self, data: PublicData, downloads: Downloads, today: date, measure: str | None):
        self.data, self.today, self.measure = data, today, measure
        self.table = downloads.table
        self.kept: dict[date, pd.DataFrame] = {}  # files that cover every stock, read once


def _row(day: date, known: datetime, value: float) -> dict:
    return dict(observed_on=day.isoformat(), known_at=known.astimezone(UTC).isoformat(),
                value=float(value))  # fmt: skip


def _weeks(daily: pd.Series, delay: timedelta, how: str = "sum") -> pd.DataFrame:
    """Whole weeks (Monday to Sunday) of a daily series; a week with a missing day is left out."""
    weekly = daily.resample("W-SUN").agg([how, "count"])
    rows = [_row(d.date(), datetime.combine(d.date() + timedelta(days=1), time(0), UTC) + delay, v)
            for d, v, n in weekly.itertuples() if n == 7]  # fmt: skip
    return pd.DataFrame(rows, columns=READING_COLUMNS[1:])


def _slug(text: str) -> str:
    """A file name that no other text gets: long texts and other alphabets lose letters in it."""
    short = re.sub(r"[^A-Za-z0-9]+", "_", text)[:60]
    return f"{short}-{hashlib.sha256(text.encode()).hexdigest()[:12]}"


def _text(item: object, what: str, pattern: str = r"[^\x00-\x1f]{1,200}") -> str:
    if not isinstance(item, str) or not re.fullmatch(pattern, item.strip()):
        raise DataError(f"give {what} for each stock")
    return item.strip()


def _wikipedia(f: Fetch, sym: str, item: object, start: date) -> pd.DataFrame:
    page = _text(item, "the title of an English Wikipedia page").replace(" ", "_")

    def load() -> pd.DataFrame:
        path = (f"api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
                f"{quote(page, safe='')}/daily/{start:%Y%m%d}/{f.today:%Y%m%d}")  # fmt: skip
        got = f.data.open_json("wikimedia.org", path, f"page views of {page}")
        views = pd.Series({pd.Timestamp(r["timestamp"][:8]): r["views"] for r in got["items"]})
        return _weeks(views.sort_index().asfreq("D"), timedelta(days=2))

    return f.table(f"wikipedia-{_slug(page)}-{start}-{f.today}", load)


def _short_volume(f: Fetch, sym: str, item: object, start: date) -> pd.DataFrame:
    """One file covers every stock, so each day is downloaded once, for all of them."""
    wanted, cal, rows = clean_symbol(_text(item, "the ticker")).replace("-", "/"), nyse(), []
    wanted = wanted.replace(".", "/")
    days = cal.sessions_between(start, f.today - timedelta(days=1))
    last_of_week = [d for d, after in zip(days, [*days[1:], None], strict=True)
                    if after is None or after.isocalendar()[:2] != d.isocalendar()[:2]]  # fmt: skip
    for day in last_of_week:

        def load(day: date = day) -> pd.DataFrame:
            try:
                raw = f.data.open_bytes("cdn.finra.org",
                                        f"equity/regsho/daily/CNMSshvol{day:%Y%m%d}.txt",
                                        "FINRA short volume")  # fmt: skip
            except NotThere:
                return pd.DataFrame(columns=["Symbol", "ShortVolume", "TotalVolume"])
            try:  # quoting and NA words off: tickers such as NA are real
                got = pd.read_csv(io.BytesIO(raw), sep="|", quoting=csv.QUOTE_NONE, dtype=str,
                                  keep_default_na=False)  # fmt: skip
                got = got[["Symbol", "ShortVolume", "TotalVolume"]]
            except (KeyError, ValueError):
                raise DataError("FINRA short volume: not in the documented layout") from None
            return got[got["TotalVolume"] != ""]

        t = f.table(f"finra-{day}", load)
        hit = t[t["Symbol"] == wanted]
        if len(hit) and float(hit["TotalVolume"].iloc[0]) > 0:
            known = datetime.combine(day, time(18), ET)
            share = float(hit["ShortVolume"].iloc[0]) / float(hit["TotalVolume"].iloc[0])
            rows.append(_row(day, known, share))
    return pd.DataFrame(rows, columns=READING_COLUMNS[1:])


# Government shutdowns held reports back for weeks: those count as known after the backlog.
CFTC_BACKLOG = ((date(2013, 10, 1), date(2013, 11, 5), date(2013, 11, 15)),
                (date(2023, 1, 31), date(2023, 3, 14), date(2023, 3, 24)),
                (date(2018, 12, 18), date(2019, 3, 5), date(2019, 3, 15)),
                (date(2025, 9, 23), date(2026, 1, 13), date(2026, 1, 31)))  # fmt: skip


def _futures(f: Fetch, sym: str, item: object, start: date) -> pd.DataFrame:
    code = _text(item, "a CFTC contract market code such as 067651", r"[0-9A-Z+]{5,6}")

    def load() -> pd.DataFrame:
        got = f.data.open_json("publicreporting.cftc.gov", "resource/6dca-aqww.json",
                               "CFTC positions", {
            "$where": f"cftc_contract_market_code='{code}' AND "
                      f"report_date_as_yyyy_mm_dd>='{start}T00:00:00'",
            "$order": "report_date_as_yyyy_mm_dd", "$limit": "5000"})  # fmt: skip
        rows = []
        for r in got:
            day = date.fromisoformat(r["report_date_as_yyyy_mm_dd"][:10])
            known = day + timedelta(days=6)
            for first, last, out in CFTC_BACKLOG:
                if first <= day <= last:
                    known = max(known, out)
            net = float(r["noncomm_positions_long_all"]) - float(r["noncomm_positions_short_all"])
            if float(r["open_interest_all"]) > 0:
                rows.append(_row(day, datetime.combine(known, time(18), ET),
                                 net / float(r["open_interest_all"])))  # fmt: skip
        return pd.DataFrame(rows, columns=READING_COLUMNS[1:])

    return f.table(f"cftc-b-{_slug(code)}-{start}-{f.today}", load)


def _ships(f: Fetch, sym: str, item: object, start: date) -> pd.DataFrame:
    port = _text(item, "a PortWatch id: port776 or chokepoint1", r"(port|chokepoint)\d{1,5}")
    layer = "Daily_Ports_Data" if port.startswith("port") else "Daily_Chokepoints_Data"
    column = "portcalls" if port.startswith("port") else "n_total"

    def load() -> pd.DataFrame:
        daily: dict[pd.Timestamp, float] = {}
        while True:
            got = f.data.open_json(
                "services9.arcgis.com",
                f"weJ1QsnbMYJlCHdG/ArcGIS/rest/services/{layer}/FeatureServer/0/query",
                "PortWatch ship calls",
                dict(where=f"portid='{port}' AND date>=DATE '{start}'",
                     outFields=f"date,{column}", orderByFields="date", resultOffset=len(daily),
                     resultRecordCount=1000, f="json"))  # fmt: skip
            new = got.get("features", [])
            for x in new:
                day = x["attributes"]["date"]
                stamp = pd.Timestamp(day, unit="ms") if isinstance(day, int) else pd.Timestamp(day)
                daily[stamp.normalize()] = float(x["attributes"][column])
            if not new or not got.get("exceededTransferLimit"):
                break
        if not daily:
            return pd.DataFrame(columns=READING_COLUMNS[1:])
        weeks = _weeks(pd.Series(daily).sort_index().asfreq("D"), timedelta(days=14))
        # the site opened then and filled in the years before: nobody could have used them earlier
        weeks["known_at"] = weeks["known_at"].clip(lower=PORTWATCH_OPENED)
        return weeks

    return f.table(f"ships-b-{port}-{start}-{f.today}", load)


def _news(f: Fetch, sym: str, item: object, start: date) -> pd.DataFrame:
    words = _text(item, "a news search such as '\"Delta Air Lines\"'")
    mode = {"volume": "timelinevol", "tone": "timelinetone"}[f.measure]

    def load() -> pd.DataFrame:
        got = f.data.open_json("api.gdeltproject.org", "api/v2/doc/doc", "news coverage", dict(
            query=words, mode=mode, format="json", startdatetime=f"{start:%Y%m%d}000000",
            enddatetime=f"{f.today:%Y%m%d}000000"))  # fmt: skip
        lines = got.get("timeline") or [dict(data=[])]
        daily = pd.Series({pd.Timestamp(r["date"][:8]): float(r["value"])
                           for r in lines[0]["data"]}, dtype=float)  # fmt: skip
        if daily.empty:
            return pd.DataFrame(columns=READING_COLUMNS[1:])
        return _weeks(daily.sort_index().asfreq("D"), timedelta(days=1), "mean")

    return f.table(f"news-{f.measure}-{_slug(words)}-{start}-{f.today}", load)


def _place(item: object) -> satellite.Place:
    if not isinstance(item, dict) or not {"lat", "lon"} <= set(item) <= {"lat", "lon", "size_km"}:
        raise DataError('give a place such as {"lat": 33.74, "lon": -118.26, "size_km": 3}')
    return satellite.Place(**item)


def _satellite(f: Fetch, sym: str, item: object, start: date) -> pd.DataFrame:
    """One reading a month: the average of its first two clear passes."""
    place = _place(item)

    def one(month: pd.Period) -> pd.DataFrame:
        def load() -> pd.DataFrame:
            seen = []
            for scene in satellite.scenes(f.data, place, month.year, month.month):
                got = satellite.measure(f.data, scene, place)
                if got is not None:
                    seen.append(got | dict(day=scene.day.isoformat(),
                                           known_at=scene.known_at.isoformat()))  # fmt: skip
                if len(seen) == 2:
                    break
            return pd.DataFrame(seen, columns=["day", "known_at", *satellite.MEASURES])

        file = f"satellite-{place.lat:.4f}-{place.lon:.4f}-{place.size_km:g}-{month}"
        # these two months were once saved with the archive's faulty passes in them
        return f.table(file + ("-b" if str(month) in ("2022-01", "2022-02") else ""), load)

    # finished months only: the present one could still change
    months = pd.period_range(start, pd.Period(f.today, "M") - 1, freq="M")
    with ThreadPoolExecutor(max_workers=8) as pool:
        tables = [t for t in pool.map(one, months) if len(t)]
    rows = [_row(date.fromisoformat(t["day"].iloc[-1]),
                 datetime.fromisoformat(t["known_at"].iloc[-1]), t[f.measure].mean())
            for t in tables]  # fmt: skip
    return pd.DataFrame(rows, columns=READING_COLUMNS[1:])


SOURCES = {
    "wikipedia_views": Source(
        "How many people read a company's or product's Wikipedia page each week.",
        "the title of the English Wikipedia page", date(2015, 7, 1),
        "two days after the week ends", _wikipedia,
        limits="A page that was renamed starts at zero under its new name. Attention rises for "
               "good and bad news alike."),
    "short_volume": Source(
        "Share of off-exchange trading that was short sales, on the last trading day of each week.",
        "the ticker", date(2018, 8, 1), "18:00 New York time the same day", _short_volume,
        limits="Off-exchange trades only. Market makers sell short all day, so a high share is "
               "normal and is not the same as bets against the stock."),
    "futures_positions": Source(
        "Net position of large speculators in a futures market, as a share of open contracts.",
        "a CFTC contract market code from find_code, e.g. 067651 crude oil",
        date(2000, 1, 1), "six days after the Tuesday it describes; later during shutdowns",
        _futures, limits="About a commodity or index, not about one company."),
    "ship_calls": Source(
        "Ships calling at a port, or passing a chokepoint, each week (IMF PortWatch).",
        "a PortWatch id from find_code, such as chokepoint1", date(2019, 1, 1),
        "two weeks after the week ends, never before the site opened on 15 November 2023",
        _ships,
        limits="Counts are estimated from ship radio signals and past weeks are revised later, so "
               "old values may differ from what was published at the time."),
    "news": Source(
        "Worldwide online news about a search phrase each week (GDELT).",
        "a search phrase, company names in double quotes", date(2017, 1, 1),
        "one day after the week ends", _news, ("volume", "tone"),
        limits="Names shared with other things bring in unrelated stories."),
    "satellite": Source(
        "A monthly measure of a place, from free 10 m satellite pictures (Sentinel-2).",
        'a place: {"lat": 33.74, "lon": -118.26, "size_km": 3}', satellite.FIRST_DAY,
        "when that day's picture was published", _satellite, tuple(satellite.MEASURES),
        limits="A car is half a pixel. Good for fields, reservoirs, mines, building sites and "
               "large yards. Snow and low sun change brightness: use yearly=1."),
    "company_figures": Source(
        "One figure from a company's quarterly reports to the SEC, as first filed.",
        "the ticker", date(2009, 6, 1), "22:00 New York time on the day of the filing",
        filings.filed_figures, tuple(filings.FIGURES),
        limits="Four numbers a year, so use lookback 4 to 12. The earnings release often says the "
               "same some days earlier. Banks and insurers lack some figures. Cash has seasons: "
               "use yearly=1 for cash_vs_profit. Companies that no longer exist are missing.",
        by_ticker=True),
    "earnings_dates": Source(
        "The moments a company reported its results (SEC form 8-K, item 2.02). Not a number: made "
        "for the ideas earnings_move and drop_without_news.",
        "the ticker", date(2004, 9, 1), "the minute the SEC accepted it", filings.earnings_dates,
        limits="Some companies publish hours before they file, and warnings before the results "
               "count too. Companies that no longer exist are missing.", by_ticker=True),
    "short_interest": Source(
        "Shares sold short and not yet bought back, counted twice a month (FINRA).",
        "the ticker", date(2017, 12, 29), "nine trading days after the count; FINRA publishes on "
        "the seventh business day", filings.short_interest, filings.SHORT_INTEREST,
        limits="A real count of bets against the stock, unlike short_volume, but about two weeks "
               "old when it comes out. FINRA corrects old files, so a few values may differ from "
               "what was published first.", by_ticker=True),
}  # fmt: skip


def _most(s: Source) -> int:
    return MAX_TICKERS if s.by_ticker else MAX_ITEMS


@tool
def list_sources() -> dict:
    """The public sources that can become a series, what each says and when it is known."""
    return dict(
        sources={k: dict(what=s.what, give_for_each_stock=s.item, history_from=str(s.first),
                         counts_as_known=s.known, measures=list(s.measures), limits=s.limits,
                         most_stocks=_most(s))
                 for k, s in SOURCES.items()},
        satellite_measures=satellite.MEASURES, company_figures_measures=filings.FIGURES,
        also=dict(company_filings="to read: company_facts and insider_purchases",
                  pictures="get_picture shows you a place; then use record_reading"))  # fmt: skip


@tool
def find_code(source: str, text: str) -> dict:
    """The code of a port or strait (ship_calls) or of a futures market (futures_positions).

    text is part of its English name, such as "Los Angeles", "Suez" or "copper"."""
    words = _text(text, "part of a name", r"[\w .&/()-]{2,60}").upper()
    if source == "ship_calls":
        found = []
        for layer in ("PortWatch_ports_database", "PortWatch_chokepoints_database"):
            got = tools._data.open_json(
                "services9.arcgis.com",
                f"weJ1QsnbMYJlCHdG/ArcGIS/rest/services/{layer}/FeatureServer/0/query",
                "PortWatch list of ports",
                dict(where=f"UPPER(fullname) LIKE '%{words}%'", outFields="portid,fullname",
                     returnGeometry="false", resultRecordCount=MAX_CODES, f="json"))  # fmt: skip
            found += [dict(code=x["attributes"]["portid"], name=x["attributes"]["fullname"])
                      for x in got.get("features", [])]  # fmt: skip
    elif source == "futures_positions":
        since = datetime.now(UTC).date() - timedelta(days=60)  # markets reported today
        got = tools._data.open_json(
            "publicreporting.cftc.gov", "resource/6dca-aqww.json", "CFTC list of markets", {
                "$select": "distinct cftc_contract_market_code, market_and_exchange_names",
                "$where": f"upper(market_and_exchange_names) like '%{words}%' AND "
                          f"report_date_as_yyyy_mm_dd>='{since}T00:00:00'",
                "$limit": str(MAX_CODES)})  # fmt: skip
        found = [dict(code=r["cftc_contract_market_code"], name=r["market_and_exchange_names"])
                 for r in got]  # fmt: skip
    else:
        raise WorkspaceError("only ship_calls and futures_positions use codes")
    return dict(found=found, note="" if found else "nothing by that name; try a shorter word")


@tool
def list_series() -> dict:
    """The saved series of readings, downloaded or written down by an agent."""
    return dict(series=Workspace().series())


@tool
def fetch_series(name: str, source: str, items: dict[str, str | dict], start: str,
                 measure: str | None = None) -> dict:  # fmt: skip
    """Download a public number for each stock into a new series that public_signal can use
    (earnings_dates: that earnings_move and drop_without_news can use).

    items maps a stock to what the source needs (see list_sources), for example
    {"AAPL": "Apple Inc."} for wikipedia_views, or {"AAPL": "AAPL"} where the ticker is needed.
    Choose places and pages for a reason you can state.
    Large downloads take several calls: while the status is 'incomplete', call again unchanged."""
    ws = Workspace()
    if source not in SOURCES:
        raise WorkspaceError(f"unknown source; choose one of {sorted(SOURCES)}")
    spec, today = SOURCES[source], datetime.now(UTC).date()
    if any(s["series"] == check_name(name) for s in ws.series()):
        raise WorkspaceError(f"series {name} exists; pick a new name")
    if not isinstance(items, dict) or not 1 <= len(items) <= _most(spec):
        raise WorkspaceError(f"items must hold 1 to {_most(spec)} stocks")
    if (measure in spec.measures) != bool(spec.measures) or (measure and not spec.measures):
        raise WorkspaceError(f"measure must be one of {list(spec.measures)}" if spec.measures
                             else f"{source} takes no measure")  # fmt: skip
    first = max(spec.first, tools._day(start, "start"))
    got = Downloads(ws, today)
    fetch, parts = Fetch(tools._data, got, today, measure), []
    try:
        for sym, item in items.items():
            for pause in (15, 30, 60, None):  # an agent cannot wait by itself
                try:
                    got_one = spec.read(fetch, sym, item, first)
                    break
                except NotThere:
                    if not spec.by_ticker:
                        raise
                    got_one = pd.DataFrame(columns=READING_COLUMNS[1:])
                    break
                except RateLimited:
                    if pause is None:
                        raise
                    tools._data.wait(pause)
            parts.append(got_one.assign(symbol=clean_symbol(sym)))
    except (RateLimited, OutOfTime) as err:
        return dict(status="incomplete", reason=str(err), files_ready=got.ready,
                    next="Call fetch_series again with the same arguments.")  # fmt: skip
    table = pd.concat(parts, ignore_index=True)
    now = datetime.now(UTC).isoformat()  # whatever a source's usual delay, it is public by now
    table["known_at"] = [min(k, now, key=datetime.fromisoformat) for k in table["known_at"]]
    empty = [s for s, p in zip(items, parts, strict=True) if p.empty]
    if empty and (not spec.by_ticker or len(empty) == len(items)):
        raise DataError(f"no readings for {empty}: check what was given for them")
    notes = [f"{source}: {spec.what} Counts as known {spec.known}. {spec.limits}"]
    if empty:
        notes.append(f"{name} has no readings for {', '.join(empty)}: never bought by this idea.")
    about = ws.save_series(name, table, notes=notes,
                           items={clean_symbol(s): v for s, v in items.items()},
                           source=source + (f" ({measure})" if measure else ""))  # fmt: skip
    return dict(status="ready", series=about, no_readings_for=empty)


@tool
def get_picture(lat: float, lon: float, size_km: float = 3.0, on_or_before: str | None = None,
                ) -> dict:  # fmt: skip
    """The newest clear satellite picture of a place, for you to look at (10 m per pixel).

    Ask twice with different days to compare. Write what you see with record_reading."""
    place, today = _place(dict(lat=lat, lon=lon, size_km=size_km)), datetime.now(UTC).date()
    day = today if on_or_before is None else min(today, tools._day(on_or_before, "on_or_before"))
    png, scene, clear = satellite.picture(tools._data, place, day)
    name = f"{place.lat:.4f}_{place.lon:.4f}_{place.size_km:g}km_{scene.day}.png"
    path: Path = Workspace().home / "pictures" / name
    path.write_bytes(png)
    return dict(picture=name, picture_file=str(path), taken_on=str(scene.day),
                published=scene.known_at.isoformat(), clear_share=round(clear, 3), up="north",
                source="Contains modified Copernicus Sentinel data")  # fmt: skip


@tool
def record_reading(series: str, symbol: str, value: float, seen: str, agent: str,
                   observed_on: str, picture: str | None = None) -> dict:  # fmt: skip
    """Write down one number you read from a picture or a text, for a stock.

    Use the same question and scale every time (for example 'share of the yard that is full, 0 to
    1'). The reading counts from this moment on, never earlier, because an AI may already know what
    happened after an old picture was taken."""
    ws = Workspace()
    if isinstance(value, bool) or not isinstance(value, int | float) or not abs(value) < 1e15:
        raise WorkspaceError("value must be an ordinary number")
    if not (isinstance(seen, str) and 1 <= len(seen) <= 1000):
        raise WorkspaceError("seen must say in up to 1000 characters what you saw")
    day = tools._day(observed_on, "observed_on")
    if day > datetime.now(UTC).date():
        raise WorkspaceError("observed_on is in the future")
    if picture is not None and picture not in {p.name for p in (ws.home / "pictures").iterdir()}:
        raise WorkspaceError("picture must be a name that get_picture returned")
    agent = os.environ.get("FIRM_ENGINE_AGENT") or agent  # the name the team gave it counts
    n = ws.add_judged(series, dict(symbol=clean_symbol(symbol), observed_on=day.isoformat(),
                                   value=float(value), seen=seen, agent=check_name(agent),
                                   picture=picture))  # fmt: skip
    return dict(series=series, readings=n, note="Counts as known from now.")
