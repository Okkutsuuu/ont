"""NYSE regular-session calendar, 2005-01-01 .. 2029-12-31, from two static files.

Source: engine/data/nyse_calendar_2005_2026.csv (weekday closures, early closes and one late
open). Generated offline on 2026-12-13 with pandas_market_calendars 5.7.1 (exchange_calendars
4.13.4) in a scratch environment that is not a dependency, then cross-checked against the
NYSE holiday rules (tests/test_calendar.py). One-off closures included: 2007-01-02,
2012-10-29/30, 2018-12-05, 2025-01-09. Closures announced after mid-2026 are not in the file.
engine/data/nyse_calendar_2027_2029.csv is copied from the NYSE Group announcement of
2026-12-22 (2027, 2028 and 2029 holidays and early closings).
No network access, no third-party calendar package at run time.
"""

from __future__ import annotations

import bisect
import csv
from datetime import date, datetime, time, timedelta
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")
FIRST_DAY = date(2005, 1, 1)
LAST_DAY = date(2029, 12, 31)
REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)
CALENDAR_FILE = Path(__file__).parent / "data" / "nyse_calendar_2005_2026.csv"
CALENDAR_FILES = (CALENDAR_FILE, CALENDAR_FILE.with_name("nyse_calendar_2027_2029.csv"))


class CalendarRangeError(ValueError):
    """A date or time outside the calendar's 2005-2029 coverage."""


class NYSECalendar:
    def __init__(self, *paths: Path):
        closed: set[date] = set()
        self._open: dict[date, time] = {}
        self._close: dict[date, time] = {}
        for path in paths or CALENDAR_FILES:
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    d = date.fromisoformat(row["date"])
                    kind = row["kind"]
                    if kind == "closed":
                        closed.add(d)
                    elif kind == "early_close":
                        self._close[d] = time.fromisoformat(row["time_et"])
                    elif kind == "late_open":
                        self._open[d] = time.fromisoformat(row["time_et"])
                    else:
                        raise ValueError(f"unknown calendar kind {kind!r}")
        days = (FIRST_DAY + timedelta(i) for i in range((LAST_DAY - FIRST_DAY).days + 1))
        self.sessions: list[date] = [d for d in days if d.weekday() < 5 and d not in closed]
        self._index = {d: i for i, d in enumerate(self.sessions)}

    def is_session(self, d: date) -> bool:
        return d in self._index

    def _check(self, d: date) -> date:
        if not self.is_session(d):
            raise ValueError(f"{d} is not an NYSE session")
        return d

    def open_at(self, d: date) -> datetime:
        return datetime.combine(self._check(d), self._open.get(d, REGULAR_OPEN), tzinfo=ET)

    def close_at(self, d: date) -> datetime:
        return datetime.combine(self._check(d), self._close.get(d, REGULAR_CLOSE), tzinfo=ET)

    def offset(self, d: date, n: int) -> date:
        """The session n sessions after session d (n may be 0 or negative)."""
        i = self._index[self._check(d)] + n
        if not 0 <= i < len(self.sessions):
            raise CalendarRangeError("session offset leaves the 2005-2029 calendar")
        return self.sessions[i]

    def next_session_after(self, d: date) -> date:
        """First session strictly after calendar day d (d need not be a session)."""
        i = bisect.bisect_right(self.sessions, d)
        if i >= len(self.sessions):
            raise CalendarRangeError("no session after the end of the 2005-2029 calendar")
        return self.sessions[i]

    def sessions_between(self, start: date, end: date) -> list[date]:
        """Sessions s with start <= s <= end."""
        lo = bisect.bisect_left(self.sessions, start)
        hi = bisect.bisect_right(self.sessions, end)
        return self.sessions[lo:hi]

    def first_open_after(self, t: datetime) -> date:
        """The session whose regular open is strictly after the aware time t."""
        if t.tzinfo is None:
            raise ValueError("time must be timezone-aware")
        local = t.astimezone(ET)
        if not FIRST_DAY <= local.date() <= LAST_DAY:
            raise CalendarRangeError("time outside the 2005-2029 calendar")
        d = local.date()
        if self.is_session(d) and self.open_at(d) > t:
            return d
        return self.next_session_after(d)


@cache
def nyse() -> NYSECalendar:
    return NYSECalendar()


def earliest_action_at(
    release_at: datetime, extra_delay: int | timedelta = 0, cal: NYSECalendar | None = None
) -> datetime:
    """First regular-session NYSE open strictly after release_at, plus an extra delay.

    extra_delay as an int = whole trading sessions added after that open (unit:
    "+1 trading day"); as a timedelta = elapsed time added to release_at (in UTC, so DST
    changes cannot shift it) before looking for the next open.
    """
    cal = cal or nyse()
    if release_at.tzinfo is None:
        raise ValueError("release_at must be timezone-aware")
    t, sessions = release_at.astimezone(UTC), 0
    if isinstance(extra_delay, timedelta):
        if extra_delay < timedelta(0):
            raise ValueError("extra_delay must not be negative")
        t = t + extra_delay
    else:
        sessions = int(extra_delay)
        if sessions < 0:
            raise ValueError("extra_delay must not be negative")
    return cal.open_at(cal.offset(cal.first_open_after(t), sessions))
