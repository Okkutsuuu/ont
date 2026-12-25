from datetime import date, datetime, time, timedelta

import pytest

from engine.calendar import ET, UTC, CalendarRangeError, earliest_action_at, nyse

ONE_OFF_CLOSURES = {
    date(2007, 1, 2),
    date(2012, 10, 29),
    date(2012, 10, 30),
    date(2018, 12, 5),
    date(2025, 1, 9),
}


def _nth(y, m, wd, n):
    if n > 0:
        d = date(y, m, 1) + timedelta((wd - date(y, m, 1).weekday()) % 7)
        return d + timedelta(7 * (n - 1))
    d = date(y, m + 1, 1) - timedelta(1)
    return d - timedelta((d.weekday() - wd) % 7)


def _easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    g = (b - (b + 8) // 25 + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    return date(y, (h + l_ - 7 * m + 114) // 31, (h + l_ - 7 * m + 114) % 31 + 1)


def _observed(d, saturday_moves_back=True):
    if d.weekday() == 5:
        return d - timedelta(1) if saturday_moves_back else None
    return d + timedelta(1) if d.weekday() == 6 else d


def _rule_holidays():
    out = set()
    for y in range(2005, 2030):
        out |= {
            _observed(date(y, 1, 1), saturday_moves_back=False),
            _nth(y, 1, 0, 3),
            _nth(y, 2, 0, 3),
            _easter(y) - timedelta(2),
            _nth(y, 5, 0, -1),
            _observed(date(y, 7, 4)),
            _nth(y, 9, 0, 1),
            _nth(y, 11, 3, 4),
            _observed(date(y, 12, 25)),
        }
        if y >= 2022:
            out.add(_observed(date(y, 6, 19)))
    return {d for d in out if d is not None}


def test_static_file_matches_nyse_holiday_rules():
    cal = nyse()
    weekdays = [
        date(2005, 1, 1) + timedelta(i)
        for i in range((date(2029, 12, 31) - date(2005, 1, 1)).days + 1)
    ]
    closed = {d for d in weekdays if d.weekday() < 5 and not cal.is_session(d)}
    assert closed == _rule_holidays() | ONE_OFF_CLOSURES
    assert len([d for d in cal.sessions if d.year <= 2026]) == 5534


def test_early_close_and_late_open():
    cal = nyse()
    assert cal.close_at(date(2014, 11, 28)).time() == time(13, 0)  # day after Thanksgiving
    assert cal.close_at(date(2019, 7, 3)).time() == time(13, 0)
    assert cal.close_at(date(2019, 7, 5)).time() == time(16, 0)
    assert cal.open_at(date(2006, 12, 27)).time() == time(9, 32)
    # NYSE Group announcement of 2026-12-22
    early = [date(2027, 11, 26), date(2028, 7, 3), date(2028, 11, 24), date(2029, 7, 3),
             date(2029, 11, 23), date(2029, 12, 24)]  # fmt: skip
    late = [d for d in cal.sessions if d.year >= 2027]
    assert [d for d in late if cal.close_at(d).time() == time(13, 0)] == early
    # Juneteenth was first observed in 2022 (Mon 2022-06-20); 2021-06-18 was a normal session.
    assert cal.is_session(date(2021, 6, 18))
    assert not cal.is_session(date(2022, 6, 20))


def et(*a):
    return datetime(*a, tzinfo=ET)


@pytest.mark.parametrize(
    ("release", "expected"),
    [
        (et(2014, 2, 21, 12, 35, 40), et(2014, 2, 24, 9, 30)),  # SM: in-session Fri -> Mon open
        (et(2018, 2, 14, 20, 43, 47), et(2018, 2, 15, 9, 30)),  # OLN: after close
        (et(2018, 3, 14, 16, 31), et(2018, 3, 15, 9, 30)),  # PDM: 31 min after close (EDT)
        (et(2019, 5, 15, 16, 1), et(2019, 5, 16, 9, 30)),  # 16:01 ET -> next session
        (et(2019, 5, 15, 9, 29), et(2019, 5, 15, 9, 30)),  # 09:29 ET -> same-day open
        (et(2019, 5, 15, 9, 30), et(2019, 5, 16, 9, 30)),  # exactly at the open: strictly after
        (et(2019, 5, 18, 11, 0), et(2019, 5, 20, 9, 30)),  # Saturday -> Monday
        (et(2015, 4, 2, 17, 0), et(2015, 4, 6, 9, 30)),  # Good Friday skipped
        (et(2012, 10, 26, 18, 0), et(2012, 10, 31, 9, 30)),  # Hurricane Sandy closures
        (et(2006, 12, 27, 9, 31), et(2006, 12, 27, 9, 32)),  # late open day
    ],
)
def test_earliest_action_at(release, expected):
    assert earliest_action_at(release) == expected


def test_dst_boundaries_use_the_right_offset():
    # 2014-03-10 is the first weekday on EDT: 13:35Z = 09:35 EDT, after the open (13:30Z).
    # A fixed EST offset would read 08:35 and wrongly enter the same day.
    got = earliest_action_at(datetime(2014, 3, 10, 13, 35, tzinfo=UTC))
    assert got == et(2014, 3, 11, 9, 30)
    assert got.astimezone(UTC) == datetime(2014, 3, 11, 13, 30, tzinfo=UTC)
    # 2014-11-03 is the first weekday back on EST: 14:25Z = 09:25 EST, before the 14:30Z open.
    got = earliest_action_at(datetime(2014, 11, 3, 14, 25, tzinfo=UTC))
    assert got.astimezone(UTC) == datetime(2014, 11, 3, 14, 30, tzinfo=UTC)


def test_extra_delay_sessions_and_time():
    base = et(2014, 2, 21, 12, 35, 40)
    assert earliest_action_at(base, 1) == et(2014, 2, 25, 9, 30)
    assert earliest_action_at(base, 2) == et(2014, 2, 26, 9, 30)
    early = et(2019, 5, 15, 8, 0)
    assert earliest_action_at(early, timedelta(hours=1)) == et(2019, 5, 15, 9, 30)
    assert earliest_action_at(early, timedelta(hours=2)) == et(2019, 5, 16, 9, 30)
    # a delay across the spring-forward weekend is elapsed time, not wall time:
    # Sat 09:00 EST + 48h = Mon 10:00 EDT (after the open) -> Tue; wall time would give Mon.
    sat = et(2014, 3, 8, 9, 0)
    assert earliest_action_at(sat, timedelta(hours=48)) == et(2014, 3, 11, 9, 30)
    with pytest.raises(ValueError):
        earliest_action_at(base, -1)


def test_exit_example():
    # entry 2021-03-03 open; close of day 60 -> sale at the 2021-05-28 open
    cal = nyse()
    assert cal.offset(date(2021, 3, 3), 61) == date(2021, 5, 28)


def test_naive_time_and_range_refused():
    with pytest.raises(ValueError):
        earliest_action_at(datetime(2014, 2, 21, 12, 0))
    with pytest.raises(CalendarRangeError):
        earliest_action_at(et(2004, 6, 1, 12, 0))
    with pytest.raises(CalendarRangeError):
        earliest_action_at(et(2029, 12, 31, 17, 0))
