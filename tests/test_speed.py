"""Speed: 10 years x 10 symbols of daily bars through the full replay path in under 60 s.

SYNTHETIC random-walk bars (seeded). Load through the snapshot store and the guarded loader,
then replay one event every 60 sessions per symbol (sizing, filters, fill, stop checks, exit).
"""

import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from engine.account import Account
from engine.calendar import earliest_action_at, nyse
from engine.execution import execute
from engine.guards import GUARDS
from engine.hypotheses import View, get
from engine.prices import PriceHistory, load_prices
from engine.snapshot import SnapshotStore, make_manifest
from tests.synth import sessions

LEAD = GUARDS["insider_cluster"]


def _bars(symbol, days, rng):
    n = len(days)
    close = 30.0 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    opn = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.005, n))
    hi = np.maximum(opn, close) * (1 + np.abs(rng.normal(0, 0.005, n)))
    lo = np.minimum(opn, close) * (1 - np.abs(rng.normal(0, 0.005, n)))
    vol = rng.uniform(2e5, 2e6, n)
    return pd.DataFrame({"date": pd.to_datetime(days), "symbol": symbol, "open": opn,
                         "high": hi, "low": lo, "close": close, "volume": vol})  # fmt: skip


@pytest.mark.slow
def test_ten_years_ten_symbols_under_60s(tmp_path):
    rng = np.random.default_rng(7)
    days = [d for d in sessions(date(2010, 1, 4), 2600) if d <= date(2019, 12, 31)]
    snap = tmp_path / "snapshots" / "synthetic" / "speed"
    snap.mkdir(parents=True)
    pd.concat([_bars(f"S{i:02d}", days, rng) for i in range(10)]).to_parquet(
        snap / "prices.parquet", index=False
    )
    make_manifest(snap, source="synthetic")

    t0 = time.perf_counter()
    data, _ = SnapshotStore(tmp_path / "snapshots").read_input(snap / "prices.parquet")
    history = PriceHistory(load_prices(data, "prices.parquet", LEAD))
    hyp, cal, statuses = get("insider_cluster"), nyse(), []
    for i in range(10):
        sym = f"S{i:02d}"
        for k in range(300, len(days) - 30, 60):
            release = cal.close_at(days[k]) + timedelta(hours=1)  # after-close acceptance
            eaa = earliest_action_at(release)
            sig = pd.DataFrame([dict(event_id=f"{sym}-{k}", symbol=sym, cluster_value_usd=1e5,
                                     n_owners=2, release_at=pd.Timestamp(release))])  # fmt: skip
            view = View(eaa, eaa.date(), cal.offset(eaa.date(), -1), sig, history)
            order = hyp.signals(view).iloc[0].to_dict()
            statuses.append(execute(order, history, Account(), LEAD).status)
    elapsed = time.perf_counter() - t0

    assert len(days) >= 2500 and len(statuses) >= 350
    assert statuses.count("filled") > 0
    assert elapsed < 60.0, f"{elapsed:.1f}s"
    print(f"\nspeed: {len(statuses)} events over 10y x 10 symbols in {elapsed:.2f}s")
