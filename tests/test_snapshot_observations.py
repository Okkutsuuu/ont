import io
import json

import pandas as pd
import pytest

from engine.observations import (
    OBS_COLUMNS,
    filter_releases,
    load_observations,
    point_in_time,
)
from engine.snapshot import SnapshotError, SnapshotStore, make_manifest


def _snap(tmp_path, name="snap1", files=None):
    d = tmp_path / "snapshots" / "src" / name
    d.mkdir(parents=True)
    for fname, text in (files or {"a.csv": "x,y\n1,2\n"}).items():
        (d / fname).write_text(text)
    make_manifest(d, source="synthetic")
    return d


def test_verified_read_and_record(tmp_path):
    d = _snap(tmp_path)
    store = SnapshotStore(tmp_path / "snapshots")
    data, rec = store.read_input(d / "a.csv")
    assert data == b"x,y\n1,2\n"
    assert rec.snapshot_id == "snap1" and rec.bytes == 8 and len(rec.sha256) == 64


def test_checksum_mismatch_refused(tmp_path):
    d = _snap(tmp_path)
    store = SnapshotStore(tmp_path / "snapshots")
    (d / "a.csv").write_text("x,y\n1,3\n")  # same length, different content
    with pytest.raises(SnapshotError, match="checksum mismatch"):
        store.read_input(d / "a.csv")


def test_checked_on_every_load(tmp_path):
    d = _snap(tmp_path)
    store = SnapshotStore(tmp_path / "snapshots")
    store.read_input(d / "a.csv")  # first load fine
    (d / "a.csv").write_text("x,y\n1,2\n3,4\n")
    with pytest.raises(SnapshotError):
        store.read_input(d / "a.csv")  # second load re-hashes


def test_unlisted_and_outside_files_refused(tmp_path):
    d = _snap(tmp_path)
    (d / "late.csv").write_text("added after the manifest\n")
    outside = tmp_path / "loose.csv"
    outside.write_text("x\n")
    store = SnapshotStore(tmp_path / "snapshots")
    with pytest.raises(SnapshotError, match="not listed"):
        store.read_input(d / "late.csv")
    with pytest.raises(SnapshotError, match="not inside any snapshot"):
        store.read_input(outside)


def test_manifest_is_write_once_and_rejects_escaping_paths(tmp_path):
    d = _snap(tmp_path)
    with pytest.raises(SnapshotError, match="write-once"):
        make_manifest(d, source="synthetic")
    m = json.loads((d / "manifest.json").read_text())
    m["files"][0]["path"] = "../evil.csv"
    (d / "manifest.json").write_text(json.dumps(m))
    store = SnapshotStore(tmp_path / "snapshots")  # an unusable manifest refuses on read
    with pytest.raises(SnapshotError, match="escapes"):
        store.read_input(d / "a.csv")


def test_unrelated_broken_manifest_does_not_block_other_snapshots(tmp_path):
    good = _snap(tmp_path, "good")
    junk = tmp_path / "snapshots" / "other" / "junk"
    junk.mkdir(parents=True)
    (junk / "manifest.json").write_text("{not json")
    (junk / "x.csv").write_text("x\n")
    store = SnapshotStore(tmp_path / "snapshots")
    assert store.read_input(good / "a.csv")[1].snapshot_id == "good"
    with pytest.raises(SnapshotError, match="unusable manifest"):
        store.read_input(junk / "x.csv")


def _obs_rows():
    base = dict(
        source="s", entity="E", metric="m", geography="g", period_start="2014-01-01",
        period_end="2014-01-31", event_time="2014-01-31", ingested_at="2026-12-13T00:00:00Z",
        snapshot_id="snap1",
    )  # fmt: skip
    rows = [
        dict(base, value=1.0, release_at="2014-02-10T21:00:00Z", release_basis="observed",
             vintage=1),
        dict(base, value=1.5, release_at="2014-03-10T21:00:00Z", release_basis="modeled",
             vintage=2),
        dict(base, value=9e9, release_at="2014-06-10T21:00:00Z", release_basis="observed",
             vintage=3),  # poison: future-dated extreme revision
        dict(base, value=7.0, release_at=None, release_basis="unknown", vintage=4),
    ]  # fmt: skip
    df = pd.DataFrame(rows)[OBS_COLUMNS]
    buf = io.BytesIO()
    df.to_parquet(buf)
    return load_observations(buf.getvalue())


def test_unknown_dropped_and_observed_only_drops_modeled():
    obs = _obs_rows()
    kept, c = filter_releases(obs)
    assert len(kept) == 3 and c.dropped_unknown_basis == 1
    assert (c.kept_observed, c.kept_modeled) == (2, 1)
    kept, c = filter_releases(obs, observed_only=True)
    assert set(kept["release_basis"]) == {"observed"}
    assert c.dropped_modeled_observed_only == 1 and c.kept_modeled == 0


def test_availability_exclusions_drop_whole_periods():
    obs = _obs_rows()
    ex = pd.DataFrame([dict(source="s", start="2014-03-01", end="2014-03-31", reason="gap")])
    kept, c = filter_releases(obs, exclusions=ex)
    assert c.dropped_excluded_period == 1
    assert sorted(kept["vintage"]) == [1, 3]
    other = pd.DataFrame([dict(source="other", start="2014-01-01", end="2014-12-31", reason="x")])
    assert filter_releases(obs, exclusions=other)[1].dropped_excluded_period == 0


def test_point_in_time_vintages_and_poison():
    obs, _ = filter_releases(_obs_rows())
    t = pd.Timestamp
    assert point_in_time(obs, t("2014-02-01T00:00:00Z")).empty
    assert point_in_time(obs, t("2014-02-11T00:00:00Z"))["value"].tolist() == [1.0]
    # the revision is not visible one second before its own release_at
    assert point_in_time(obs, t("2014-03-10T20:59:59Z"))["value"].tolist() == [1.0]
    assert point_in_time(obs, t("2014-03-10T21:00:00Z"))["value"].tolist() == [1.5]
    # the future-dated extreme value never reaches an earlier decision
    for day in pd.date_range("2014-02-11", "2014-06-10", freq="D", tz="UTC"):
        assert point_in_time(obs, day)["value"].max() < 1e9
    with pytest.raises(ValueError):
        point_in_time(obs, pd.Timestamp("2014-03-11"))


def test_missing_release_at_on_known_basis_rejected():
    obs = _obs_rows()
    obs.loc[0, "release_at"] = pd.NaT
    with pytest.raises(ValueError, match="1 rows lack release_at"):
        filter_releases(obs)
