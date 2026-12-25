"""insider_cluster sizing and filters on SYNTHETIC bars, hand-computed answers."""

from datetime import date, datetime

import pandas as pd
import pytest

from engine.account import Account
from engine.calendar import ET, nyse
from engine.costs import CostModel
from engine.execution import execute
from engine.guards import GUARDS, GuardError
from engine.hypotheses import View, get
from engine.hypotheses.insider_cluster import InsiderCluster, InsiderClusterConfig, rank_for_slots
from engine.prices import PriceHistory
from tests.synth import bars, sessions_until, set_bar

LEAD = GUARDS["insider_cluster"]
ENTRY = date(2014, 2, 24)  # SM-like timing: accepted Fri 2014-02-21 12:35 ET -> Mon open
PREV = date(2014, 2, 21)


def frame(n=300, extra=None, close=100.0, volume=1e6):
    df = bars("SYN", sessions_until(PREV, n), close, volume=volume, range_pct=0.0)
    for day, vals in (extra or {}).items():
        df = set_bar(df, day, **vals)
    return df


def history(n=300, extra=None, actions=None, close=100.0, volume=1e6):
    return PriceHistory(frame(n, extra, close, volume), actions), sessions_until(PREV, n)


def signal(**kw):
    base = dict(event_id="insider-cluster:1:acc-1", issuer_cik=1, symbol="SYN",
                release_at_utc="2014-02-21T17:35:40Z", release_basis="observed",
                earliest_action_at="2014-02-24 09:30:00-05:00", cluster_value_usd=250000.0,
                n_owners=2, cooldown_ok=True, a4_pass_or=True)  # fmt: skip
    return pd.DataFrame([base | kw])


def order(hist, sig=None, **cfg):
    view = View(datetime(2014, 2, 24, 9, 30, tzinfo=ET), ENTRY, PREV,
                sig if sig is not None else signal(), hist)  # fmt: skip
    return InsiderCluster(InsiderClusterConfig(**cfg)).signals(view).iloc[0]


def designed_moves(days):
    # worst close-to-next-open: C=104 -> O=96.72 (-7.0%); worst open-to-next-open: O=100 -> 92
    # (-8.0%) with the prior close at 90 so that pair's close-to-open is +2.2%.
    return {days[150]: dict(close=104.0), days[151]: dict(open=96.72),
            days[200]: dict(close=90.0), days[201]: dict(open=92.0)}  # fmt: skip


def test_sizing_known_answer_hand_computed_m():
    hist, days = history(extra=designed_moves(sessions_until(PREV, 300)))
    o = order(hist)
    assert o["decision"] == "order"
    assert o["M"] == pytest.approx(0.08)  # max(7.0%, 8.0%)
    assert o["L"] == pytest.approx(0.18)
    # flat bars -> CS 0 -> h = 5 bps floor; N = 10 / (L + 4 x (h + 0.10%))
    # = 10 / (0.18 + 0.006) = $53.7634, sized at the 2x stress in every run
    assert o["sizing_half_spread_bps"] == pytest.approx(5.0)
    assert o["notional_usd"] == pytest.approx(10 / (0.18 + 4 * 0.0015))
    assert o["notional_usd"] == pytest.approx(53.763441, abs=1e-6)
    assert o["risk_usd"] == pytest.approx(10.0)  # incl. entry + stop-exit costs
    assert o["limit_px"] == pytest.approx(102.0)  # prior close 100 + 2%
    assert o["sizing_sessions"] == 300


@pytest.mark.parametrize("m", [1.0, 2.0])
def test_sizes_59_89_through_the_pipeline_in_both_runs(m):
    # SYNTHETIC: H/L = 100 x (1 +- 0.00319) -> CS 63.8 bps -> h = 31.9 bps; one open at 94.98
    # after a close of 100, far outside the 20-session CS window -> M = 0.0502, L = 0.1502.
    # N = 10 / (0.1502 + 4 x (0.00319 + 0.001)) = $59.89 at m = 1 and m = 2
    days = sessions_until(PREV, 300)
    after = bars("SYN", [nyse().offset(ENTRY, k) for k in range(25)], 100.0, range_pct=0.00319)
    df = set_bar(bars("SYN", days, 100.0, range_pct=0.00319), days[100], open=94.98)
    hist, costs = PriceHistory(pd.concat([df, after])), CostModel(cost_multiplier=m)
    view = View(datetime(2014, 2, 24, 9, 30, tzinfo=ET), ENTRY, PREV, signal(), hist, costs)
    o = InsiderCluster().signals(view).iloc[0]
    assert (o["M"], o["L"]) == (pytest.approx(0.0502), pytest.approx(0.1502))
    assert o["sizing_half_spread_bps"] == pytest.approx(31.9)
    assert o["notional_usd"] == pytest.approx(59.894586, abs=1e-6)
    assert round(o["notional_usd"], 2) == 59.89 and o["risk_usd"] == pytest.approx(10.0)
    acct = Account(costs=costs)  # the account's own cost-inclusive check accepts it at $10
    out = execute(o.to_dict(), hist, acct, LEAD)
    assert out.entry_fill is not None and out.status == "filled"
    assert out.entry_fill.half_spread_bps == pytest.approx(31.9 * m)  # P&L costs follow the run


@pytest.mark.parametrize("k", [0, 1, 10, 21, 24])
def test_bars_after_the_decision_time_leave_eligibility_sizing_and_h_unchanged(k):
    # every bar from k sessions after entry on is poisoned (k = 0: the entry day's high, low,
    # close and volume; the entry open is the fill at the decision time and stays 100)
    days = sessions_until(PREV, 300)
    before = set_bar(bars("SYN", days, 100.0, range_pct=0.00319), days[100], open=94.98)
    clean = bars("SYN", [nyse().offset(ENTRY, j) for j in range(25)], 100.0, range_pct=0.00319)
    noisy = clean.copy()
    late = noisy["date"] >= pd.Timestamp(nyse().offset(ENTRY, k))
    noisy.loc[late, ["high", "low", "close", "volume"]] = [1e6, 0.01, 0.5, 1e12]
    noisy.loc[late & (noisy["date"] > pd.Timestamp(ENTRY)), "open"] = 0.01
    cols = ["decision", "reason", "M", "L", "notional_usd", "risk_usd", "limit_px",
            "sizing_half_spread_bps", "adv20_usd", "prev_close_as_traded"]  # fmt: skip
    rows, fills, exits = [], [], []
    for after in (clean, noisy):
        hist = PriceHistory(pd.concat([before, after]))
        view = View(datetime(2014, 2, 24, 9, 30, tzinfo=ET), ENTRY, PREV, signal(), hist)
        o = InsiderCluster().signals(view).iloc[0]
        acct = Account()
        out = execute(o.to_dict(), hist, acct, LEAD)
        assert out.entry_fill is not None and "before entry" not in out.reason  # eligible
        risk = next(r["risk_usd"] for r in acct.audit.records if r["kind"] == "fill")
        rows.append(o[cols].tolist())
        fills.append((out.entry_fill.half_spread_bps, risk))
        # poisoned opens inside the window (k <= 21) are suspected splits, unconfirmed
        exits.append(out.exit_fill.half_spread_bps if out.exit_fill else out.status)
    assert rows[0] == rows[1] and fills[0] == fills[1]
    assert fills[0][0] == pytest.approx(31.9) and fills[0][1] == pytest.approx(10.0)
    assert exits[0] == pytest.approx(31.9)
    assert exits[1] == (pytest.approx(31.9) if k > 21 else "unpriced_split")


def test_min_rule_and_flat_history():
    hist, _ = history()
    # max notional: M = 0, h = 0.05% floor: N = 10 / (0.10 + 4 x 0.0015) = $94.34
    assert order(hist)["notional_usd"] == pytest.approx(10 / 0.106)
    assert round(order(hist)["notional_usd"], 2) == 94.34  # the $240 cap never binds
    # with L >= 0.10 the $240 cap cannot bind at $10 risk; check min() with a lower cap
    assert order(hist, max_notional_usd=50.0)["notional_usd"] == pytest.approx(50.0)
    # 50 * (0.10 + 4 * 0.0015) = 5.30
    assert order(hist, max_notional_usd=50.0)["risk_usd"] == pytest.approx(5.30)


def test_split_in_window_is_adjusted_and_entry_day_split_moves_the_limit():
    days = sessions_until(PREV, 300)
    df = bars("SYN", days, 100.0, range_pct=0.0)
    df.loc[df["date"] >= pd.Timestamp(days[250]), ["open", "close"]] = 50.0  # 2-for-1
    ca = pd.DataFrame({"symbol": ["SYN", "SYN"], "date": pd.to_datetime([days[250], ENTRY]),
                       "action": ["split", "split"], "value": [2.0, 2.0]})  # fmt: skip
    o = order(PriceHistory(df, ca))
    assert o["M"] == pytest.approx(0.0)  # unadjusted it would read a -50% move
    assert o["limit_px"] == pytest.approx(50.0 / 2 * 1.02)  # second split takes effect at entry


def test_poison_future_rows_never_reach_sizing():
    df = frame(extra=designed_moves(sessions_until(PREV, 300)))
    after = [ENTRY, nyse().offset(ENTRY, 1)]  # unknown at the order time
    poison = bars("SYN", after, [1e6, 0.01], opens=[0.01, 1e6], volume=1e12)
    a, b = order(PriceHistory(df)), order(PriceHistory(pd.concat([df, poison])))
    cols = ["M", "L", "notional_usd", "limit_px", "adv20_usd", "prev_close_as_traded"]
    assert a[cols].tolist() == b[cols].tolist()
    assert a["M"] == pytest.approx(0.08)


def test_filters_and_history_floor():
    assert order(history(n=249)[0])["reason"].startswith("no_trade: 249 sessions")
    assert order(history(n=250)[0])["decision"] == "order"
    assert "below $5" in order(history(close=4.99)[0])["reason"]
    assert "dollar volume" in order(history(volume=49_000)[0])["reason"]  # $4.9M ADV
    hist, _ = history()
    assert order(hist, signal(median_form4_price=79.0))["decision"] == "no_trade"
    assert order(hist, signal(median_form4_price=80.0))["decision"] == "order"
    assert order(hist, signal(median_form4_price=125.0))["decision"] == "order"


def test_missing_prior_session_row_is_unpriced():
    days = sessions_until(PREV, 300)
    df = bars("SYN", days[:-1], 100.0)  # no row on 2014-02-21
    o = order(PriceHistory(df))
    assert o["decision"] == "unpriced" and "session before entry" in o["reason"]
    assert order(PriceHistory(bars("OTHER", days, 100.0)))["decision"] == "unpriced"


def test_load_signals_schema_and_guard():
    h = get("insider_cluster")
    csv = signal().to_csv(index=False).encode()
    assert len(h.load_signals(csv, "s.csv", LEAD)) == 1
    with pytest.raises(ValueError, match="missing columns"):
        h.load_signals(signal().drop(columns="symbol").to_csv(index=False).encode(), "s.csv",
                       LEAD)  # fmt: skip
    late = signal(release_at_utc="2021-09-16T20:00:00Z").to_csv(index=False).encode()
    with pytest.raises(GuardError):
        h.load_signals(late, "s.csv", LEAD)
    two = pd.concat([signal(), signal(event_id="e2", release_basis="unknown", release_at_utc="")])
    assert len(h.load_signals(two.to_csv(index=False).encode(), "s.csv", LEAD)) == 2


def test_cooldown_ok_required_boolean_and_false_rows_dropped_with_counts():
    # one signal per issuer per 90 days
    h, csv = get("insider_cluster"), lambda df: df.to_csv(index=False).encode()
    with pytest.raises(ValueError, match=r"missing columns \['cooldown_ok'\]"):
        h.load_signals(csv(signal().drop(columns="cooldown_ok")), "s.csv", LEAD)
    for bad in ("", "maybe", "2"):
        with pytest.raises(ValueError, match="non-boolean cooldown_ok"):
            h.load_signals(csv(signal(cooldown_ok=bad)), "s.csv", LEAD)
    rows = pd.concat([signal(), signal(event_id="e2", cooldown_ok="false"),
                      signal(event_id="e3", cooldown_ok=0), signal(event_id="e4")])  # fmt: skip
    kept, counts = h.filter_signals(h.load_signals(csv(rows), "s.csv", LEAD))
    assert kept["event_id"].tolist() == ["insider-cluster:1:acc-1", "e4"]
    assert counts == dict(signals_in=4, cooldown_dropped=2, a4_rule="or", a4_dropped=0,
                          a4_unverified_rows=0, a4_unverified_kept=0, a4_signals_after_or=4,
                          signals_out=2)  # fmt: skip


def test_a4_pass_column_required_for_the_selected_rule_and_false_rows_dropped():
    # fail closed, no pass-through
    csv = lambda df: df.to_csv(index=False).encode()  # noqa: E731
    with pytest.raises(ValueError, match="missing column a4_pass_or .*refused"):
        get("insider_cluster").load_signals(csv(signal().drop(columns="a4_pass_or")), "s.csv",
                                            LEAD)  # fmt: skip
    sens = get("insider_cluster", a4_rule="soi_first")
    with pytest.raises(ValueError, match="missing column a4_pass_soi_first"):
        sens.load_signals(csv(signal()), "s.csv", LEAD)
    with pytest.raises(ValueError, match="non-boolean a4_pass_or"):
        get("insider_cluster").load_signals(csv(signal(a4_pass_or="")), "s.csv", LEAD)
    rows = pd.concat([
        signal(a4_pass_soi_first=True),
        signal(event_id="e2", a4_pass_or=False, a4_pass_soi_first=False),
        signal(event_id="e3", a4_pass_soi_first=False),  # differs between the rules
        signal(event_id="e4", release_at_utc="2018-06-01T20:00:00Z", a4_pass_soi_first=False),
        signal(event_id="e5", cooldown_ok=False, a4_pass_or=False, a4_pass_soi_first=False),
    ])  # fmt: skip
    for rule, kept_ids, dropped in (("or", ["insider-cluster:1:acc-1", "e3", "e4"], 1),
                                    ("soi_first", ["insider-cluster:1:acc-1"], 3)):  # fmt: skip
        h = get("insider_cluster", a4_rule=rule)
        kept, counts = h.filter_signals(h.load_signals(csv(rows), "s.csv", LEAD))
        assert kept["event_id"].tolist() == kept_ids
        assert counts == dict(signals_in=5, cooldown_dropped=1, a4_rule=rule, a4_dropped=dropped,
                              a4_unverified_rows=0, a4_unverified_kept=0, a4_signals_after_or=3,
                              a4_signals_after_soi_first=1,
                              a4_rules_differ_by_year={"2014": 1, "2018": 1},
                              signals_out=len(kept_ids))  # fmt: skip


def test_a4_status_unverified_is_a_counted_label_never_a_pass():
    # a4_status VERIFIED | UNVERIFIED, absent -> "unstated"
    csv = lambda df: df.to_csv(index=False).encode()  # noqa: E731
    h, sens = get("insider_cluster"), get("insider_cluster", a4_rule="soi_first")
    rows = pd.concat([signal(a4_status="UNVERIFIED"),
                      signal(event_id="e2", a4_status=" unverified "),
                      signal(event_id="e3", a4_status="VERIFIED"),
                      signal(event_id="e4", a4_status="verified", a4_pass_or=False),
                      signal(event_id="e5", a4_status="UNVERIFIED", cooldown_ok=False),
                      ])  # fmt: skip
    df = h.load_signals(csv(rows), "s.csv", LEAD)
    assert df["a4_status"].tolist() == ["UNVERIFIED"] * 2 + ["VERIFIED"] * 2 + ["UNVERIFIED"]
    kept, counts = h.filter_signals(df)
    assert kept["event_id"].tolist() == ["insider-cluster:1:acc-1", "e2", "e3"]
    assert (counts["a4_unverified_rows"], counts["a4_unverified_kept"]) == (3, 2)
    assert counts["a4_dropped"] == 1 and counts["signals_out"] == 3  # e4 stays dropped
    assert h.load_signals(csv(signal()), "s.csv", LEAD)["a4_status"].tolist() == ["unstated"]
    for bad in ("maybe", ""):
        with pytest.raises(ValueError, match="1 rows with an unknown a4_status"):
            h.load_signals(csv(signal(a4_status=bad)), "s.csv", LEAD)
    with pytest.raises(ValueError, match="a4_status UNVERIFIED and a4_pass_or False"):
        h.load_signals(csv(signal(a4_status="UNVERIFIED", a4_pass_or=False)), "s.csv", LEAD)
    with pytest.raises(ValueError, match="non-boolean a4_pass_or"):  # still strictly boolean
        h.load_signals(csv(signal(a4_pass_or="UNVERIFIED")), "s.csv", LEAD)
    # --a4-rule soi_first: the same checks against a4_pass_soi_first
    row = signal(a4_pass_or=False, a4_pass_soi_first=True, a4_status="unverified")
    kept, counts = sens.filter_signals(sens.load_signals(csv(row), "s.csv", LEAD))
    assert len(kept) == 1 and counts["a4_unverified_kept"] == 1
    with pytest.raises(ValueError, match="a4_status UNVERIFIED and a4_pass_soi_first False"):
        sens.load_signals(csv(signal(a4_pass_soi_first=False, a4_status="UNVERIFIED")), "s.csv",
                          LEAD)  # fmt: skip
    with pytest.raises(ValueError, match="non-boolean a4_pass_soi_first"):
        sens.load_signals(csv(signal(a4_pass_soi_first="UNVERIFIED")), "s.csv", LEAD)


def test_modeled_release_needs_a_release_basis_note():
    # a MODELED row with no release_basis_note is REFUSED; observed rows may omit it
    csv = lambda df: df.to_csv(index=False).encode()  # noqa: E731
    h = get("insider_cluster")
    with pytest.raises(ValueError, match="1 release_basis=modeled rows and no release_basis_note"):
        h.load_signals(csv(signal(release_basis="modeled")), "s.csv", LEAD)
    for blank in ("", "   "):
        with pytest.raises(ValueError, match="1 release_basis=modeled rows with a blank"):
            h.load_signals(csv(signal(release_basis="modeled", release_basis_note=blank)),
                           "s.csv", LEAD)  # fmt: skip
    assert len(h.load_signals(csv(signal()), "s.csv", LEAD)) == 1  # observed, no column
    assert len(h.load_signals(csv(signal(release_basis_note="")), "s.csv", LEAD)) == 1
    # another order of the columns, with made-up values
    v2 = ["event_id", "issuer_cik", "symbol", "release_at_utc", "release_basis",
          "earliest_action_at", "cluster_value_usd", "cooldown_ok", "a4_pass_or", "a4_status",
          "release_basis_note"]  # fmt: skip
    row = signal(release_basis="modeled", a4_status="UNVERIFIED", release_basis_note="SYNTH")
    df = h.load_signals(csv(row[v2]), "s.csv", LEAD)
    assert df.loc[0, ["a4_status", "release_basis_note"]].tolist() == ["UNVERIFIED", "SYNTH"]


def test_two_same_day_events_rows_by_event_id_ranking_only_for_slots():
    # C020-22: "small" (SYN, $110k) is listed before "big" (OTH, $9m, 3 owners); both enter at
    # the same open. Order rows keep table order; only rank_for_slots applies the ranking
    sigs = pd.concat(
        [
            signal(event_id="small", cluster_value_usd=110000.0),
            signal(event_id="big", symbol="OTH", cluster_value_usd=9e6, n_owners=3),
        ]
    )
    view = View(datetime(2014, 2, 24, 9, 30, tzinfo=ET), ENTRY, PREV, sigs, history()[0])
    orders = InsiderCluster().signals(view)
    assert orders["event_id"].tolist() == ["small", "big"]
    by_id = orders.set_index("event_id")
    assert (by_id.loc["small", "symbol"], by_id.loc["small", "decision"]) == ("SYN", "order")
    assert (by_id.loc["big", "symbol"], by_id.loc["big", "decision"]) == ("OTH", "unpriced")
    assert rank_for_slots(orders)["event_id"].tolist() == ["big", "small"]
    ties = pd.concat(
        [signal(event_id="a"), signal(event_id="b", n_owners=3), signal(event_id="c")]
    )  # same $: more insiders first, then table order
    assert rank_for_slots(ties)["event_id"].tolist() == ["b", "a", "c"]


def test_mixed_iso_timestamps_parse_and_sector_passes_through():
    rows = pd.concat([
        signal(),
        signal(event_id="e2", release_at_utc="2014-02-21 17:35:40"),
        signal(event_id="e3", release_at_utc="2014-02-21T17:35:40.000+00:00"),
    ])  # fmt: skip
    df = get("insider_cluster").load_signals(rows.to_csv(index=False).encode(), "s.csv", LEAD)
    assert df["release_at"].notna().all() and df["release_at"].nunique() == 1
    assert order(history()[0], signal(sector="Energy"))["sector"] == "Energy"


def test_assumed_readings_are_tagged_and_the_rank_tie_rule_is_unchanged():
    # tag only, no behavior change
    from engine.hypotheses.insider_cluster import RANK_TIE_RULE
    from engine.universe import ASSUMED

    assert len(ASSUMED) == 7 and all(a.startswith("ASSUMED ") for a in ASSUMED)
    assert RANK_TIE_RULE == "rank-tie rule: table order (ASSUMED), mechanics only, feeds no verdict"
    ties = pd.DataFrame({"event_id": ["c", "a", "b", "big"], "cluster_value_usd": [1e5] * 3 + [9e6],
                         "n_owners": [2, 2, 2, 3]})  # fmt: skip
    assert rank_for_slots(ties)["event_id"].tolist() == ["big", "c", "a", "b"]  # table order
