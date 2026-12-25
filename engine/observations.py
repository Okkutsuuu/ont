"""Observations with release timestamps, availability exclusions and the point-in-time view.

release_at is the first verifiable public release (UTC); release_basis is
observed | modeled | unknown. unknown rows are dropped, rows released inside an
availability_exclusions period are dropped, observed-only mode drops modeled rows, and every
run reports how many observed and modeled rows it used.
"""

from __future__ import annotations

import io
import re
from dataclasses import asdict, dataclass

import pandas as pd
import pyarrow.parquet as pq

from engine.calendar import ET

OBS_COLUMNS = [
    "source", "entity", "metric", "geography", "value", "period_start", "period_end",
    "event_time", "release_at", "release_basis", "ingested_at", "vintage", "snapshot_id",
]  # fmt: skip
EXCLUSION_COLUMNS = ["source", "start", "end", "reason"]
BASES = {"observed", "modeled", "unknown"}
PIT_KEY = ["source", "entity", "metric", "geography", "period_start", "period_end"]


class ExclusionsError(ValueError):
    """An availability_exclusions table the loader refuses: a bad period would exclude nothing."""


@dataclass(frozen=True)
class ReleaseCounts:
    rows_in: int
    dropped_unknown_basis: int
    dropped_excluded_period: int
    dropped_modeled_observed_only: int
    kept_observed: int
    kept_modeled: int

    def as_dict(self) -> dict:
        return asdict(self)


def _require(df: pd.DataFrame, cols: list[str], what: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{what}: missing columns {missing}")


def to_utc(values: pd.Series) -> pd.Series:
    """Parse timestamps to tz-aware UTC; naive values are read as UTC."""
    return pd.to_datetime(values, utc=True, errors="coerce", format="ISO8601")


def filter_releases(
    df: pd.DataFrame,
    *,
    observed_only: bool = False,
    exclusions: pd.DataFrame | None = None,
    source: str | None = None,
) -> tuple[pd.DataFrame, ReleaseCounts]:
    """Apply the release_basis and exclusion rules. `source` names the rows' source when df
    has no source column (e.g. a signal table built from sec_form4)."""
    _require(df, ["release_at", "release_basis"], "release filter")
    bad = ~df["release_basis"].isin(BASES)
    if bad.any():
        raise ValueError(f"release filter: {int(bad.sum())} rows have an invalid release_basis")
    n_in = len(df)
    unknown = df["release_basis"] == "unknown"
    out = df[~unknown]
    if out["release_at"].isna().any():
        n = int(out["release_at"].isna().sum())
        raise ValueError(f"release filter: {n} rows lack release_at but are not basis unknown")
    excluded = pd.Series(False, index=out.index)
    if exclusions is not None and len(exclusions):
        _require(exclusions, EXCLUSION_COLUMNS, "availability_exclusions")
        rel_day = out["release_at"].dt.tz_convert(ET).dt.date
        src = out["source"] if "source" in out.columns else pd.Series(source, index=out.index)
        for ex in exclusions.itertuples(index=False):
            start, end = pd.Timestamp(ex.start).date(), pd.Timestamp(ex.end).date()
            excluded |= (src == ex.source) & (rel_day >= start) & (rel_day <= end)
    out = out[~excluded]
    modeled = out["release_basis"] == "modeled"
    n_modeled_dropped = int(modeled.sum()) if observed_only else 0
    if observed_only:
        out = out[~modeled]
    counts = ReleaseCounts(
        rows_in=n_in,
        dropped_unknown_basis=int(unknown.sum()),
        dropped_excluded_period=int(excluded.sum()),
        dropped_modeled_observed_only=n_modeled_dropped,
        kept_observed=int((out["release_basis"] == "observed").sum()),
        kept_modeled=int((out["release_basis"] == "modeled").sum()),
    )
    return out, counts


def read_table(data: bytes, name: str) -> pd.DataFrame:
    """Parse verified bytes as parquet or CSV (by file name)."""
    if name.lower().endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(data))
    return pd.read_csv(io.BytesIO(data))


def ambiguous_headers(data: bytes, name: str) -> list[str]:
    """column headers read_table would not keep apart, read before any row: exact
    duplicates (parquet) and pandas' duplicate rename `name.N` while `name` is also present."""
    if name.lower().endswith(".parquet"):
        names = [str(n) for n in pq.ParquetFile(io.BytesIO(data)).schema_arrow.names]
    else:
        names = [str(n) for n in pd.read_csv(io.BytesIO(data), nrows=0).columns]
    dups = sorted({n for n in names if names.count(n) > 1})
    renamed = sorted(n for n in set(names) if (m := re.fullmatch(r"(.+)\.\d+", n))
                     and m.group(1) in names)  # fmt: skip
    return dups + renamed


def load_observations(data: bytes, name: str = "observations.parquet") -> pd.DataFrame:
    obs = read_table(data, name)
    _require(obs, OBS_COLUMNS, "observations")
    obs = obs.copy()
    for col in ("release_at", "ingested_at"):
        obs[col] = to_utc(obs[col])
    return obs


def load_exclusions(data: bytes, name: str = "availability_exclusions.parquet") -> pd.DataFrame:
    ex = read_table(data, name)
    _require(ex, EXCLUSION_COLUMNS, "availability_exclusions")
    # a period that does not parse compares False everywhere and would exclude nothing
    start = pd.to_datetime(ex["start"], errors="coerce", format="ISO8601")
    end = pd.to_datetime(ex["end"], errors="coerce", format="ISO8601")
    source = ex["source"].map(lambda v: pd.notna(v) and bool(str(v).strip())).astype(bool)
    bad = int((start.isna() | end.isna() | (end < start) | ~source).sum())
    if bad:
        raise ExclusionsError(f"availability_exclusions: {bad} rows with a blank source, an "
                              "unparseable date or an end before the start; refused")  # fmt: skip
    return ex


def point_in_time(obs: pd.DataFrame, decision_time: pd.Timestamp) -> pd.DataFrame:
    """Rows released at or before decision_time; per key, the latest vintage among them."""
    t = pd.Timestamp(decision_time)
    if t.tzinfo is None:
        raise ValueError("decision_time must be timezone-aware")
    seen = obs[obs["release_at"] <= t]
    seen = seen.sort_values(["vintage", "release_at"], kind="stable")
    return seen.groupby(PIT_KEY, dropna=False, sort=False).tail(1).sort_index()
