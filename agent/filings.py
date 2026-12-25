"""What companies filed and what brokers reported, as readings dated by when they became public.

Three sources for agent/outside.py: company figures by filing date, earnings dates (both SEC) and
short interest (FINRA). A figure is worked out only from what had been filed by that day, so a
number corrected later does not reach back into the past.
"""

from __future__ import annotations

import io
from datetime import UTC, date, datetime, time, timedelta

import pandas as pd

from agent.public_data import DataError, RateLimited, clean_symbol
from engine.calendar import ET, nyse
from engine.ideas import READING_COLUMNS

COLUMNS = READING_COLUMNS[1:]
FILED_BY = time(22)  # the SEC gives these filings a day, not a time; it accepts them until 22:00
REPORTS = ("10-Q", "10-K", "10-QT", "10-KT", "10-Q/A", "10-K/A")
TAGS = {
    "sales": ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
              "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"),
    "operating_profit": ("OperatingIncomeLoss",),
    "profit": ("NetIncomeLoss", "ProfitLoss"),
    "cash": ("NetCashProvidedByUsedInOperatingActivities",
             "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
    "shares": ("WeightedAverageNumberOfDilutedSharesOutstanding",),
    "inventory": ("InventoryNet",),
    "assets": ("Assets",),
}  # fmt: skip
FIGURES = {
    "sales_growth": "sales of the quarter against the same quarter a year earlier, 0.1 = 10% more",
    "inventory_vs_sales": "how much faster inventory grew over the year than sales did",
    "margin_change": "operating profit per dollar of sales, minus the same a year earlier",
    "cash_vs_profit": "the quarter's cash from operations minus its profit, per dollar of assets",
    "share_change": "average diluted shares against a year earlier, -0.03 = 3% fewer",
}
SHORT_INTEREST = ("days_to_cover", "change_from_last_report")
SHORT_INTEREST_SESSIONS = 9  # FINRA publishes on the 7th business day; two more to be safe


# --- company figures ------------------------------------------------------------------------------


def _facts(gaap: dict) -> dict[str, list[dict]]:
    """tag -> its values: day it starts (None for a balance), day it ends, value, filing, filed."""
    out = {}
    for tag in {t for tags in TAGS.values() for t in tags}:
        units = gaap.get(tag, {}).get("units", {})
        out[tag] = [
            dict(start=date.fromisoformat(r["start"]) if "start" in r else None,
                 end=date.fromisoformat(r["end"]), value=float(r["val"]), filing=str(r["accn"]),
                 filed=date.fromisoformat(r["filed"]))
            for r in units.get("shares" if tag in TAGS["shares"] else "USD", [])
            if r.get("form") in REPORTS and r.get("val") is not None]  # fmt: skip
    return out


class _AsFiled:
    """The figures as anyone could read them once one filing was out."""

    def __init__(self, facts: dict[str, list[dict]], filing: str, filed: date):
        self.filing, self.known = filing, {}
        for tag, rows in facts.items():
            seen = [r for r in rows if r["filed"] < filed or r["filing"] == filing]
            # the newest filing wins; this filing wins over others of the same day
            seen.sort(key=lambda r: (r["filed"], r["filing"] == filing))
            self.known[tag] = {(r["start"], r["end"]): r for r in seen}

    def quarter(self, tag: str, end: date) -> tuple[float, int] | None:
        """(value, days) of the quarter that ends then. Fourth quarters and cash flows are only
        reported for the year so far: there the part before the quarter is taken off."""
        so_far = {s: r["value"] for (s, e), r in self.known[tag].items() if s and e == end}
        for start, value in so_far.items():
            if 75 <= (end - start).days <= 120:
                return value, (end - start).days
        for start, value in so_far.items():
            before = [(e, r["value"]) for (s, e), r in self.known[tag].items()
                      if s == start and 75 <= (end - e).days <= 120]  # fmt: skip
            if before:
                e, part = max(before)
                return value - part, (end - e).days
        return None

    def year_pair(self, tags: tuple[str, ...], end: date) -> tuple[float, float, date] | None:
        """(this quarter, the same quarter a year earlier, when that one ended), one tag."""
        for tag in tags:
            now = self.quarter(tag, end)
            if now is None:
                continue
            for e in sorted({e for _, e in self.known[tag]}, reverse=True):
                if 350 <= (end - e).days <= 380:
                    then = self.quarter(tag, e)
                    if then is not None and abs(then[1] - now[1]) <= 10:
                        return now[0], then[0], e
        return None

    def balance(self, tag: str, end: date) -> float | None:
        r = self.known[tag].get((None, end))
        return r["value"] if r else None

    def share_change(self, end: date) -> float | None:
        """Both numbers from this one filing: an older filing may count from before a split."""
        mine = {k: r["value"] for k, r in self.known[TAGS["shares"][0]].items()
                if r["filing"] == self.filing}  # fmt: skip
        for (s, e), now in sorted(mine.items()):
            for (s0, e0), then in mine.items():
                if e == end and 350 <= (end - e0).days <= 380 and then > 0 \
                        and abs((e - s).days - (e0 - s0).days) <= 10:  # fmt: skip
                    return now / then - 1
        return None

    def figure(self, measure: str, end: date) -> float | None:
        if measure == "share_change":
            return self.share_change(end)
        if measure == "cash_vs_profit":
            cash, profit = (next((q for t in TAGS[k] if (q := self.quarter(t, end))), None)
                            for k in ("cash", "profit"))  # fmt: skip
            assets = self.balance("Assets", end)
            if not (cash and profit and assets) or abs(cash[1] - profit[1]) > 10:
                return None
            return (cash[0] - profit[0]) / assets
        sales = self.year_pair(TAGS["sales"], end)
        if sales is None or min(sales[:2]) <= 0:
            return None
        now, then, year_ago = sales
        if measure == "sales_growth":
            return now / then - 1
        if measure == "margin_change":
            made = self.year_pair(TAGS["operating_profit"], end)
            return made[0] / now - made[1] / then if made and made[2] == year_ago else None
        stock, before = (self.balance("InventoryNet", d) for d in (end, year_ago))
        return stock / before - now / then if stock and before and before > 0 else None


def figures(gaap: dict) -> pd.DataFrame:
    """Every measure for every quarter, from the first filing whose newest period it was."""
    facts, newest = _facts(gaap), {}
    for r in (r for rows in facts.values() for r in rows if r["start"]):
        end, _ = newest.get(r["filing"], (r["end"], None))
        newest[r["filing"]] = (max(end, r["end"]), r["filed"])
    first: dict[date, tuple[date, str]] = {}
    for filing, (end, filed) in newest.items():
        if filed >= end:
            first[end] = min(first.get(end, (filed, filing)), (filed, filing))
    rows = []
    for end, (filed, filing) in sorted(first.items()):
        seen = _AsFiled(facts, filing, filed)
        known = datetime.combine(filed, FILED_BY, ET).astimezone(UTC).isoformat()
        for measure in FIGURES:
            value = seen.figure(measure, end)
            if value is not None:
                rows.append(dict(measure=measure, observed_on=end.isoformat(), known_at=known,
                                 value=value))  # fmt: skip
    return pd.DataFrame(rows, columns=["measure", *COLUMNS])


def filed_figures(f, sym: str, item: object, start: date) -> pd.DataFrame:
    ticker = clean_symbol(item)
    t = f.table(f"figures-{ticker}-{f.today}", lambda: figures(f.data.filed_facts(ticker)))
    t = t[(t["measure"] == f.measure) & (t["observed_on"] >= start.isoformat())]
    return t[COLUMNS].reset_index(drop=True)


# --- earnings dates -------------------------------------------------------------------------------


def earnings_dates(f, sym: str, item: object, start: date) -> pd.DataFrame:
    ticker = clean_symbol(item)

    def load() -> pd.DataFrame:
        rows = {}
        for known, _ in f.data.earnings_releases(ticker, start):
            day = known.astimezone(ET).date().isoformat()
            rows.setdefault(day, dict(observed_on=day, value=1.0,
                                      known_at=known.astimezone(UTC).isoformat()))  # fmt: skip
        return pd.DataFrame(list(rows.values()), columns=COLUMNS)

    return f.table(f"earnings-{ticker}-{start}-{f.today}", load)


# --- short interest -------------------------------------------------------------------------------


def settlement_days(start: date, end: date) -> list[date]:
    """The two days a month short positions are counted: the 15th and the last day of the month,
    or the trading day before."""
    out, cal = [], nyse()
    for month in pd.period_range(start, end, freq="M"):
        for day in (date(month.year, month.month, 15), month.end_time.date()):
            while not cal.is_session(day):
                day -= timedelta(days=1)
            if start <= day <= end:
                out.append(day)
    return out


def _short_positions(f, day: date) -> pd.DataFrame:
    """Every stock of one report. The download is kept, and read only once for all stocks."""

    def load() -> pd.DataFrame:
        raw = f.data.open_bytes("cdn.finra.org", f"equity/otcmarket/biweekly/shrt{day:%Y%m%d}.csv",
                                "FINRA short interest")  # fmt: skip
        try:  # NA words off: tickers such as NA are real
            got = pd.read_csv(io.BytesIO(raw), sep="|", dtype=str, keep_default_na=False,
                              encoding_errors="replace")  # fmt: skip
            out = pd.DataFrame(dict(
                code=got["symbolCode"], split=(got["stockSplitFlag"] != "").astype(int),
                short=pd.to_numeric(got["currentShortPositionQuantity"], errors="coerce"),
                before=pd.to_numeric(got["previousShortPositionQuantity"], errors="coerce"),
                traded=pd.to_numeric(got["averageDailyVolumeQuantity"], errors="coerce"),
            ))  # fmt: skip
        except (KeyError, ValueError):
            raise DataError("FINRA short interest: not in the documented layout") from None
        return out[out["code"].str.fullmatch(r"[A-Z]+")]

    if day not in f.kept:
        t = f.table(f"short-interest-{day}", load)
        f.kept[day] = t.set_index(t["code"].fillna("NA"))
    return f.kept[day]


def short_interest(f, sym: str, item: object, start: date) -> pd.DataFrame:
    code, cal, rows = clean_symbol(item).replace(".", "").replace("-", ""), nyse(), []
    for day in settlement_days(start, f.today):
        out = cal.offset(day, SHORT_INTEREST_SESSIONS)
        if out >= f.today:
            continue
        try:
            t = _short_positions(f, day)
        except RateLimited:
            raise
        except DataError:  # FINRA answers 403, not 404, for a file it does not have
            if (f.today - day).days <= 30:
                continue  # the newest report can be late
            raise DataError(f"FINRA short interest: no answer for the report of {day}") from None
        if code not in t.index:
            continue
        r = t.loc[[code]].iloc[0]
        if f.measure == "days_to_cover":
            value = r["short"] / r["traded"] if r["traded"] > 0 else None
        else:  # across a split the two counts are not in the same shares
            value = r["short"] / r["before"] - 1 if r["before"] > 0 and not r["split"] else None
        if value is not None and pd.notna(value):
            known = datetime.combine(out, time(18), ET).astimezone(UTC).isoformat()
            rows.append(dict(observed_on=day.isoformat(), known_at=known, value=float(value)))
    return pd.DataFrame(rows, columns=COLUMNS)
