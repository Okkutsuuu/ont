"""Dev/holdout guards: required per hypothesis, enforced inside the loaders.

A loader refuses (raises GuardError) when any signal was released after the hypothesis's dev
cut (acceptance date in ET) or any price / corporate-action row is dated after its exit_cap
(inclusive bound). Messages carry counts and the configured dates only, never row values.
The dates were fixed before any test ran.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from engine.calendar import ET


class GuardError(RuntimeError):
    """Refused to load data that reaches past a dev/holdout boundary."""


@dataclass(frozen=True)
class Guard:
    hypothesis: str
    dev_cut: date  # signals accepted on or before this ET date
    exit_cap: date  # price reads (and exits) on or before this date, inclusive


GUARDS = {
    "insider_cluster": Guard("insider_cluster", date(2021, 3, 2), date(2021, 5, 31)),
    "ear_drift": Guard("ear_drift", date(2020, 11, 23), date(2021, 2, 27)),
}


def guard_for(hypothesis: str) -> Guard:
    try:
        return GUARDS[hypothesis]
    except KeyError:
        raise GuardError("no dev/holdout guard is configured for this hypothesis") from None


def check_signals(release_at_utc: pd.Series, guard: Guard, window: pd.Series | None = None,
                  timed: pd.Series | None = None) -> None:  # fmt: skip
    """`timed` marks the rows that must carry a release time (default: every row). A row
    without one (release_basis unknown) is still checked before any unknown-time drop: a
    release time after the dev cut or a window label other than dev refuses the table."""
    n = len(release_at_utc)
    no_time = release_at_utc.isna() if timed is None else release_at_utc.isna() & timed
    missing = int(no_time.sum())
    if missing:
        raise GuardError(f"refused: {missing} of {n} signal rows have no parseable release time")
    after = int((release_at_utc.dropna().dt.tz_convert(ET).dt.date > guard.dev_cut).sum())
    if after:
        raise GuardError(
            f"refused: {after} of {n} signal rows were released after the dev cut "
            f"{guard.dev_cut} (ET); no values shown"
        )
    if window is not None:
        not_dev = int((window.astype(str).str.strip().str.lower() != "dev").sum())
        if not_dev:
            raise GuardError(f"refused: {not_dev} of {n} signal rows are not labelled window=dev")


def check_release_parsed(written: pd.Series, parsed: pd.Series) -> None:
    """a nonblank release time that does not parse refuses the whole table, whatever
    its release_basis. Only a blank one may be untimed; an unparseable one would otherwise pass
    as an unknown-basis row and skip the dev-cut check."""
    blank = written.map(lambda v: pd.isna(v) or not str(v).strip()).astype(bool)
    bad = int((~blank & parsed.isna()).sum())
    if bad:
        raise GuardError(f"refused: {bad} of {len(written)} signal rows have a release time "
                         "that does not parse; no values shown")  # fmt: skip


def check_dates(dates: pd.Series, guard: Guard, what: str) -> None:
    n = len(dates)
    d = pd.to_datetime(dates, errors="coerce", format="ISO8601")
    missing = int(d.isna().sum())
    if missing:
        raise GuardError(f"refused: {missing} of {n} {what} rows have no parseable date")
    after = int((d.dt.date > guard.exit_cap).sum())
    if after:
        raise GuardError(
            f"refused: {after} of {n} {what} rows are dated after exit_cap {guard.exit_cap}; "
            "no values shown"
        )
