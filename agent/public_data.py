"""Public data, read-only: SEC EDGAR (free, no key), Twelve Data daily prices (free key) and the
open sources that agent/outside.py turns into readings (free, no key).

This is the only file in the repository allowed to open a network connection (scripts/guard.sh).
It sends GET requests to the hosts in HOSTS and nowhere else, never follows a redirect, and never
puts a key or contact address in an error, a file or a log. Each user brings their own:

    SEC_USER_AGENT       the SEC asks automated clients to say who they are (name and contact)
    TWELVEDATA_API_KEY   a free key from twelvedata.com, under that user's own terms
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from datetime import UTC, date, datetime
from datetime import time as dtime
from urllib.parse import quote, urlencode, urlsplit  # noqa: F401  (quote is used by outside.py)
from xml.etree import ElementTree

import pandas as pd

from engine.calendar import ET, nyse
from engine.ideas import INSIDER_COLUMNS
from engine.prices import PRICE_COLUMNS

PICTURES = "sentinel-cogs.s3.us-west-2.amazonaws.com"
HOSTS = {  # seconds between two requests
    "www.sec.gov": 0.25, "data.sec.gov": 0.25, "api.twelvedata.com": 0.0,
    PICTURES: 0.0, "wikimedia.org": 0.1, "cdn.finra.org": 0.1,
    "publicreporting.cftc.gov": 0.5, "services9.arcgis.com": 0.5, "api.gdeltproject.org": 5.5,
}  # fmt: skip
OPEN_CLIENT = "ont"  # what the open sources see; no name or address of the person
MAX_BYTES = 60_000_000
MAX_UNPACKED = 1_500_000_000  # the SEC's largest quarter is far below this
TIMEOUT_S = 30
MAX_FILINGS = 40  # Form 4 filings read per company and call
SYMBOL = re.compile(r"[A-Z][A-Z0-9]{0,5}([.-][A-Z]{1,2})?")

Transport = Callable[[str, dict], tuple[int, bytes]]


class DataError(RuntimeError):
    """A download that did not work. The message is safe to show: no URL, key or contact."""


class RateLimited(DataError):
    """The provider asked us to slow down; what was already downloaded is kept."""


class NotThere(DataError):
    """The provider has no such file or page."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _open(url: str, headers: dict) -> tuple[int, bytes]:
    try:
        with urllib.request.build_opener(_NoRedirect).open(
            urllib.request.Request(url, headers=headers), timeout=TIMEOUT_S
        ) as res:
            return res.status, res.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as err:
        return err.code, b""


def clean_symbol(symbol: str) -> str:
    s = str(symbol).strip().upper()
    if not SYMBOL.fullmatch(s):
        raise DataError("a symbol must look like AAPL or BRK.B")
    return s


class PublicData:
    def __init__(self, transport: Transport = _open, sleep=time.sleep, now=None):
        self._send, self._sleep = transport, sleep
        self._now = now or (lambda: datetime.now(UTC))
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self._ciks: dict[str, tuple[int, str]] | None = None

    def wait(self, seconds: float) -> None:
        self._sleep(seconds)

    def _get(self, url: str, headers: dict, what: str) -> bytes:
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.hostname not in HOSTS:
            raise DataError(f"{what}: host not allowed")
        # one request at a time keeps every host under its limit; the picture archive has none
        with contextlib.nullcontext() if parts.hostname == PICTURES else self._lock:
            wait = HOSTS[parts.hostname] - (time.monotonic() - self._last.get(parts.hostname, 0))
            if wait > 0:
                self._sleep(wait)
            try:
                status, body = self._send(url, headers)
            except (OSError, ValueError) as err:
                raise DataError(f"{what}: no connection ({type(err).__name__})") from None
            finally:
                self._last[parts.hostname] = time.monotonic()
        if status in (429, 503):
            raise RateLimited(f"{what}: the provider's request limit was reached")
        if status == 403 and parts.hostname.endswith("sec.gov"):
            raise DataError(f"{what}: the SEC refused the request. SEC_USER_AGENT must hold a name "
                            "and a real email address; if it does, wait ten minutes")  # fmt: skip
        if status == 404 or (status == 400 and parts.hostname == "api.twelvedata.com"):
            raise NotThere(f"{what}: not found at the provider")
        if status != (206 if "Range" in headers else 200):
            raise DataError(f"{what}: the provider answered with status {status}")
        if b"limit requests" in body[:300]:  # GDELT says so in words, with status 200
            raise RateLimited(f"{what}: the provider's request limit was reached")
        if len(body) > MAX_BYTES:
            raise DataError(f"{what}: the answer is too large")
        return body

    def _json(self, url: str, headers: dict, what: str):
        try:
            return json.loads(self._get(url, headers, what))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise DataError(f"{what}: the provider did not answer with JSON") from None

    # --- open sources ---------------------------------------------------------------------------

    def open_bytes(self, host: str, path: str, what: str, query: dict | None = None,
                   part: tuple[int, int] | None = None) -> bytes:  # fmt: skip
        """GET from an open source; `part` = (first byte, length) reads a piece of a big file."""
        headers = {}
        headers["User-Agent"] = OPEN_CLIENT
        if part is not None:
            headers["Range"] = f"bytes={part[0]}-{part[0] + part[1] - 1}"
        url = f"https://{host}/{path}" + (f"?{urlencode(query)}" if query else "")
        return self._get(url, headers, what)

    def open_json(self, host: str, path: str, what: str, query: dict | None = None):
        try:
            return json.loads(self.open_bytes(host, path, what, query))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise DataError(f"{what}: the provider did not answer with JSON") from None

    # --- prices ---------------------------------------------------------------------------------

    def daily_prices(self, symbol: str, start: date) -> pd.DataFrame:
        """Finished daily bars, split-adjusted (dividends not included), oldest first."""
        symbol = clean_symbol(symbol)
        key = os.environ.get("TWELVEDATA_API_KEY", "").strip()
        if not key:
            raise DataError("daily prices need TWELVEDATA_API_KEY (a free key from twelvedata.com)")
        query = urlencode(dict(symbol=symbol, interval="1day", start_date=start.isoformat(),
                               outputsize=5000, order="asc", adjust="splits",
                               country="United States"))  # fmt: skip
        what = f"prices for {symbol}"
        try:
            got = self._json(f"https://api.twelvedata.com/time_series?{query}",
                             {"Authorization": f"apikey {key}"}, what)  # fmt: skip
        except NotThere:  # 400 or 404: the provider does not know this symbol (any more)
            raise NotThere(f"{what}: not available at the provider") from None
        if not isinstance(got, dict) or got.get("status") == "error" or "values" not in got:
            code = got.get("code") if isinstance(got, dict) else None
            if code == 429:
                raise RateLimited(f"{what}: the provider's request limit was reached")
            kind = NotThere if code in (400, 404) else DataError
            raise kind(f"{what}: not available (provider code {code})")
        df = pd.DataFrame(got["values"]).rename(columns={"datetime": "date"})
        if df.empty or not set(PRICE_COLUMNS) - {"symbol"} <= set(df.columns):
            raise DataError(f"{what}: no usable bars")
        df["symbol"] = symbol
        df["date"] = df["date"].astype(str).str[:10]
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        cal, now = nyse(), self._now()

        def finished(text: str) -> bool:  # a bar still trading would leak a moving price
            d = date.fromisoformat(text)
            return cal.is_session(d) and cal.close_at(d) <= now

        df = df[df["date"].map(finished)]
        crossed = df["high"] < df["low"]
        return df.loc[~crossed, PRICE_COLUMNS].reset_index(drop=True)

    # --- SEC ------------------------------------------------------------------------------------

    def _sec_headers(self) -> dict:
        who = os.environ.get("SEC_USER_AGENT", "").strip()
        if not who:
            raise DataError("SEC data needs SEC_USER_AGENT: your name and a contact address, "
                            "which the SEC asks automated clients to send")  # fmt: skip
        headers = {}
        headers["User-Agent"] = who
        return headers

    def company(self, symbol: str) -> tuple[int, str]:
        """(SEC company number, registered name) for a symbol listed today."""
        symbol = clean_symbol(symbol)
        if self._ciks is None:
            rows = self._json("https://www.sec.gov/files/company_tickers.json",
                              self._sec_headers(), "SEC company list")  # fmt: skip
            self._ciks = {str(r["ticker"]).upper(): (int(r["cik_str"]), str(r["title"]))
                          for r in rows.values()}  # fmt: skip
        hit = self._ciks.get(symbol.replace(".", "-"))
        if hit is None:
            raise NotThere(f"{symbol}: not in the SEC list of companies")
        return hit

    def insider_purchases(self, symbol: str, since: date) -> tuple[pd.DataFrame, dict]:
        """Open-market purchases (code P) from the newest Form 4 filings since a date.

        accepted_at is when the SEC accepted the filing, the first time the public could know. It
        is UTC: checked on 2026-12-25 against 1,623 Form 4 filings, whose New York dates then all
        equal their filing dates."""
        symbol = clean_symbol(symbol)
        cik, name = self.company(symbol)
        got = self._json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json",
                         self._sec_headers(), f"SEC filings of {symbol}")  # fmt: skip
        recent = pd.DataFrame(got["filings"]["recent"])
        listed_back_to = recent["filingDate"].min() if len(recent) else None
        forms = recent[(recent["form"] == "4") & (recent["filingDate"] >= since.isoformat())]
        rows, skipped = [], 0
        for f in forms.head(MAX_FILINGS).itertuples(index=False):
            document = str(f.primaryDocument).rsplit("/", 1)[-1]  # the XML, not its styled view
            accession = str(f.accessionNumber)
            if not (re.fullmatch(r"[\w.-]+\.xml", document) and re.fullmatch(r"[\d-]+", accession)):
                skipped += 1
                continue
            xml = self._get(f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                            f"{accession.replace('-', '')}/{document}",
                            self._sec_headers(), f"a Form 4 of {symbol}")  # fmt: skip
            accepted = pd.Timestamp(str(f.acceptanceDateTime))
            found = parse_form4(xml, cik)
            if found is None:
                skipped += 1
                continue
            known = accepted.tz_convert(ET).isoformat()
            rows += [dict(symbol=symbol, accession=accession, accepted_at=known, **r)
                     for r in found]  # fmt: skip
        info = dict(company=name, filings_read=min(len(forms), MAX_FILINGS) - skipped,
                    filings_unreadable=skipped, filings_not_read=max(0, len(forms) - MAX_FILINGS),
                    history_starts=listed_back_to)  # fmt: skip
        return pd.DataFrame(rows, columns=INSIDER_COLUMNS), info

    def insider_quarters(self) -> dict[tuple[int, int], str]:
        """The SEC's quarterly insider data sets: (year, quarter) -> address, read from its page
        because the folder has changed over the years."""
        page = self._get(INSIDER_PAGE, self._sec_headers(), "SEC insider data sets")
        out = {}
        for m in INSIDER_ZIP.finditer(page.decode("utf-8", "replace")):
            out[int(m[2]), int(m[3])] = "https://www.sec.gov" + m[1]
        if not out:
            raise DataError("SEC insider data sets: no files listed")
        return out

    def insider_quarter(self, url: str) -> pd.DataFrame:
        """Every open-market purchase in one quarterly data set, all companies. It gives the
        filing day only; Form 4 is accepted until 22:00 New York time, so that is when a purchase
        counts as known."""
        what = "SEC insider data set"
        body = self._get(url, self._sec_headers(), what)
        try:
            with zipfile.ZipFile(io.BytesIO(body)) as z:
                if sum(z.getinfo(name).file_size for name in INSIDER_TABLES) > MAX_UNPACKED:
                    raise DataError(f"{what}: too large once unpacked")
                filings, owners, trades = (
                    pd.read_csv(z.open(name), sep="\t", usecols=cols, dtype=str,
                                quoting=csv.QUOTE_NONE)
                    for name, cols in INSIDER_TABLES.items())  # fmt: skip
        except (zipfile.BadZipFile, KeyError, ValueError, UnicodeDecodeError):
            raise DataError(f"{what}: not in the documented layout") from None
        trades = trades[(trades["TRANS_CODE"] == "P") & (trades["TRANS_ACQUIRED_DISP_CD"] == "A")]
        filings = filings[filings["DOCUMENT_TYPE"] == "4"]
        t = trades.merge(filings, on="ACCESSION_NUMBER", validate="many_to_one")
        owners = owners[owners["ACCESSION_NUMBER"].isin(t["ACCESSION_NUMBER"])]
        owners = owners.assign(RPTOWNERCIK=owners["RPTOWNERCIK"].str.lstrip("0"))
        by_filing = owners.groupby("ACCESSION_NUMBER")
        who = pd.DataFrame(dict(
            owner=by_filing["RPTOWNERCIK"].agg(lambda v: "+".join(sorted(set(v)))),
            role=by_filing["RPTOWNER_RELATIONSHIP"].agg(
                lambda v: ", ".join(sorted(set(v.dropna()))))))  # fmt: skip
        t = t.merge(who, left_on="ACCESSION_NUMBER", right_index=True)
        shares = pd.to_numeric(t["TRANS_SHARES"], errors="coerce")
        price = pd.to_numeric(t["TRANS_PRICEPERSHARE"], errors="coerce")
        filed = pd.to_datetime(t["FILING_DATE"], format="%d-%b-%Y", errors="coerce")
        known = (filed + pd.Timedelta(hours=22)).dt.tz_localize(ET)
        out = pd.DataFrame(dict(
            cik=pd.to_numeric(t["ISSUERCIK"], errors="coerce"),
            accepted_at=known.map(lambda x: None if pd.isna(x) else x.isoformat()),
            accession=t["ACCESSION_NUMBER"], owner=t["owner"], role=t["role"],
            trade_date=pd.to_datetime(t["TRANS_DATE"], format="%d-%b-%Y", errors="coerce")
            .dt.strftime("%Y-%m-%d"),
            shares=shares, price_usd=price, value_usd=shares * price))  # fmt: skip
        good = (shares > 0) & (price > 0) & filed.notna() & out["cik"].notna()
        return out[good].astype({"cik": int}).reset_index(drop=True)

    def earnings_releases(self, symbol: str, since: date) -> list[tuple[datetime, str]]:
        """(moment the SEC accepted it, filing) of every 8-K that reports results (item 2.02)."""
        cik, _ = self.company(symbol)
        what = f"SEC filings of {clean_symbol(symbol)}"
        got = self._json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json",
                         self._sec_headers(), what)["filings"]  # fmt: skip
        parts = [got["recent"]]
        for f in got.get("files", []):  # older filings of a company with more than a thousand
            if str(f.get("filingTo", "9999")) >= since.isoformat():
                if not re.fullmatch(r"CIK\d{10}-submissions-\d{3}\.json", str(f["name"])):
                    raise DataError(f"{what}: not in the documented layout")
                parts.append(self._json(f"https://data.sec.gov/submissions/{f['name']}",
                                        self._sec_headers(), what))  # fmt: skip
        out = {}
        columns = ("form", "items", "filingDate", "acceptanceDateTime", "accessionNumber")
        for p in parts:
            if not set(columns) <= set(p):
                raise DataError(f"{what}: not in the documented layout")
            for form, items, filed, accepted, accession in zip(*(p[c] for c in columns),
                                                               strict=True):  # fmt: skip
                if form == "8-K" and "2.02" in str(items).split(",") and filed >= str(since):
                    out[str(accession)] = _accepted(accepted, date.fromisoformat(filed))
        return sorted((known, accession) for accession, known in out.items())

    def filed_facts(self, symbol: str) -> dict:
        """Every figure a company ever reported to the SEC, by accounting tag."""
        cik, _ = self.company(symbol)
        got = self._json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
                         self._sec_headers(), f"SEC facts of {clean_symbol(symbol)}")  # fmt: skip
        return got.get("facts", {}).get("us-gaap", {})

    def company_facts(self, symbol: str) -> dict:
        """The last few annual figures a company reported to the SEC, each with its filing date."""
        cik, name = self.company(symbol)
        got = self._json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
                         self._sec_headers(), f"SEC facts of {clean_symbol(symbol)}")  # fmt: skip
        gaap = got.get("facts", {}).get("us-gaap", {})
        facts = {label: _annual(gaap, tags) for label, tags in FACTS.items()}
        return dict(symbol=clean_symbol(symbol), company=name, source="SEC EDGAR company facts",
                    facts=facts)  # fmt: skip


def _accepted(stamp: object, filed: date) -> datetime:
    """The acceptance time (UTC), or the end of the filing day when it cannot be right: a filing
    accepted in the evening is dated the next business day, never an earlier one."""
    late = datetime.combine(filed, dtime(22), ET)
    try:
        known = datetime.fromisoformat(str(stamp))
    except ValueError:
        return late
    if known.tzinfo is None or known.time() == dtime(0):
        return late
    early = (filed - known.astimezone(ET).date()).days
    return known if 0 <= early <= 5 else late


INSIDER_PAGE = "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"
INSIDER_ZIP = re.compile(
    r"(/files/[a-z]+/data/insider-transactions-data-sets/(\d{4})q([1-4])_form345\.zip)"
)
INSIDER_TABLES = {
    "SUBMISSION.tsv": ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"],
    "REPORTINGOWNER.tsv": ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"],
    "NONDERIV_TRANS.tsv": ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
                           "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"],
}  # fmt: skip
FACTS = {
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "SalesRevenueNet"),
    "net_income": ("NetIncomeLoss",),
    "earnings_per_share_diluted": ("EarningsPerShareDiluted",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "total_assets": ("Assets",),
    "total_liabilities": ("Liabilities",),
    "shareholders_equity": ("StockholdersEquity",),
}  # fmt: skip


def _annual(gaap: dict, tags: tuple[str, ...], keep: int = 5) -> list[dict]:
    """Newest first. Companies switch tags over the years, so the tag with the newest year wins."""
    best: list[dict] = []
    for tag in tags:
        latest: dict[str, dict] = {}
        for unit, rows in gaap.get(tag, {}).get("units", {}).items():
            for r in rows:
                if not str(r.get("form", "")).startswith("10-K") or r.get("fp") != "FY":
                    continue
                if "start" in r:  # a 10-K also repeats quarters: keep full years only
                    days = (date.fromisoformat(r["end"]) - date.fromisoformat(r["start"])).days
                    if not 350 <= days <= 380:
                        continue
                if r["end"] not in latest or r["filed"] > latest[r["end"]]["filed"]:
                    latest[r["end"]] = dict(year_end=r["end"], value=r["val"], unit=unit,
                                            filed=r["filed"], tag=tag)  # fmt: skip
        found = sorted(latest.values(), key=lambda x: x["year_end"], reverse=True)[:keep]
        if found and (not best or found[0]["year_end"] > best[0]["year_end"]):
            best = found
    return best


def parse_form4(xml: bytes, issuer_cik: int) -> list[dict] | None:
    """Open-market purchases in one Form 4, or None when it cannot be read. A filing about
    another company (this one as the buyer) has no purchases of this company's stock."""
    if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
        return None
    try:
        root = ElementTree.parse(io.BytesIO(xml)).getroot()
        if int(root.findtext("issuer/issuerCik", "0")) != issuer_cik:
            return []
        owners, roles = [], []
        for o in root.findall("reportingOwner"):
            owners.append(o.findtext("reportingOwnerId/rptOwnerCik", "").strip().lstrip("0"))
            rel = o.find("reportingOwnerRelationship")
            for tag, text in (("isDirector", "director"), ("isOfficer", "officer"),
                              ("isTenPercentOwner", "10% owner")):  # fmt: skip
                if rel is not None and rel.findtext(tag, "").strip().lower() in ("1", "true"):
                    roles.append(text)
        out = []
        for t in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
            if t.findtext("transactionCoding/transactionCode", "").strip() != "P":
                continue
            amounts = "transactionAmounts/"
            if t.findtext(amounts + "transactionAcquiredDisposedCode/value", "").strip() != "A":
                continue
            shares = float(t.findtext(amounts + "transactionShares/value", "nan"))
            price = float(t.findtext(amounts + "transactionPricePerShare/value", "nan"))
            if not (shares > 0 and price > 0):
                continue  # the price is only in a footnote: not guessed
            out.append(dict(owner="+".join(sorted(set(owners))), role=", ".join(sorted(set(roles))),
                            trade_date=t.findtext("transactionDate/value", "").strip(),
                            shares=shares, price_usd=price, value_usd=shares * price))  # fmt: skip
        return out
    except (ElementTree.ParseError, ValueError):
        return None
