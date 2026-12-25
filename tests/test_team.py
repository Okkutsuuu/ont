"""Outside readings, satellite pictures, the idea board and the team. No network, no real agents:
every number and picture below is invented."""

import asyncio
import json
import struct
import zlib
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent import agents, board, outside, satellite, team, tools
from agent.__main__ import main as cli
from agent.public_data import DataError, PublicData
from agent.workspace import Workspace
from engine.ideas import IdeaError, check_params, signals
from engine.prices import PriceHistory

TODAY = datetime.now(UTC).date()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRM_ENGINE_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def demo(home):
    tools.TOOLS["demo_dataset"]()
    return home


def web(pages, monkeypatch=None):
    """A fake internet that also answers requests for a part of a file."""
    asked = []

    def send(url, headers):
        asked.append((url, headers))
        for part, body in pages.items():
            if part in url:
                body = body(url) if callable(body) else body
                if isinstance(body, int):
                    return body, b""
                body = body if isinstance(body, bytes) else json.dumps(body).encode()
                if "Range" in headers:
                    a, b = headers["Range"].removeprefix("bytes=").split("-")
                    return 206, body[int(a) : int(b) + 1]
                return 200, body
        return 404, b""

    data = PublicData(send, sleep=lambda s: None)
    if monkeypatch:
        monkeypatch.setattr(tools, "_data", data)
    return data, asked


# --- readings as signals -------------------------------------------------------------------------


def readings(values, start="2024-01-07", delay=2, name="s", **changes):
    days = pd.date_range(start, periods=len(values), freq="7D")
    return pd.DataFrame(dict(series=name, symbol="AAA", observed_on=days.strftime("%Y-%m-%d"),
                             known_at=days.tz_localize("UTC") + pd.Timedelta(days=delay),
                             value=[float(v) for v in values])).assign(**changes)  # fmt: skip


def found(table, **params):
    p = check_params("public_signal", dict(series="s", lookback=4) | params)
    return signals("public_signal", p, PriceHistory(pd.DataFrame(columns=["symbol"])), ["AAA"],
                   readings=table)  # fmt: skip


CALM = [10, 11, 10, 11, 10, 11]


def test_an_unusual_reading_signals_once_when_it_became_public():
    got = found(readings([*CALM, 30, 60, 11]))
    assert [s["release_at"].date() for s in got] == [date(2024, 2, 20)]  # Sunday the 18th + 2
    assert found(readings([*CALM, 30]), direction=-1) == []
    assert len(found(readings([*CALM, 1]), direction=-1)) == 1
    assert found(readings([5] * 8)) == []  # no spread, nothing to compare with


def test_later_readings_change_no_earlier_signal():
    rng = np.random.default_rng(3)
    values = rng.normal(0, 1, 200)
    whole = found(readings(values), min_move=1.0)
    for cut in (50, 120, 199):
        table = readings(values[:cut])
        known = table["known_at"].max()
        assert found(table, min_move=1.0) == [s for s in whole if s["release_at"] <= known]


def test_revisions_and_late_old_readings_do_not_signal():
    table = readings([*CALM, 11])
    later = table["known_at"].iloc[-1] + pd.Timedelta(days=9)
    revised = table.tail(1).assign(known_at=later, value=99)
    late = revised.assign(observed_on="2023-01-01")
    assert found(pd.concat([table, revised, late], ignore_index=True)) == []


def test_yearly_takes_the_season_out():
    season = [10 * np.sin(2 * np.pi * i / 52) + 0.1 * (i % 2) for i in range(156)]
    assert found(readings(season), min_move=2.5)
    assert found(readings(season), min_move=2.5, yearly=1) == []


@pytest.mark.parametrize("bad", [dict(series="../x"), dict(series=5), {}, dict(direction=0)])
def test_bad_settings_are_refused(bad):
    base = {} if bad == {} else dict(series="s")
    with pytest.raises(IdeaError):
        check_params("public_signal", base | bad)


# --- satellite -----------------------------------------------------------------------------------


def tiff(levels):
    """A tiny COG as in the archive: tiled, deflate, differences along rows, georeferenced."""
    head, body, at = bytearray(b"II*\0" + struct.pack("<I", 8)), bytearray(), 8
    base = 4096
    for n, (a, pixel, tile) in enumerate(levels):
        h, w, bands = a.shape
        first, sizes = [], []
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                t = np.zeros((tile, tile, bands), a.dtype)
                part = a[y : y + tile, x : x + tile]
                t[: part.shape[0], : part.shape[1]] = part
                raw = zlib.compress(np.diff(t, axis=1, prepend=t.dtype.type(0)).tobytes())
                first.append(base + len(body))
                sizes.append(len(raw))
                body += raw
        bits = a.dtype.itemsize * 8
        tags = [(256, "H", [w]), (257, "H", [h]), (258, "H", [bits] * bands), (259, "H", [8]),
                (277, "H", [bands]), (317, "H", [2]), (322, "H", [tile]), (323, "H", [tile]),
                (324, "I", first), (325, "I", sizes)]  # fmt: skip
        if n == 0:
            tags += [(33550, "d", [pixel, pixel, 0]), (33922, "d", [0, 0, 0, 300000, 3800040, 0])]
        extra = at + 2 + 12 * len(tags) + 4
        entries, blob = b"", b""
        for tag, kind, values in tags:
            packed = struct.pack(f"<{len(values)}{kind}", *values)
            if len(packed) > 4:
                packed, blob = struct.pack("<I", extra + len(blob)), blob + packed
            entries += struct.pack("<HHI", tag, {"H": 3, "I": 4, "d": 12}[kind], len(values))
            entries += packed.ljust(4, b"\0")
        nxt = extra + len(blob) if n < len(levels) - 1 else 0
        head += struct.pack("<H", len(tags)) + entries + struct.pack("<I", nxt) + blob
        at = nxt
    return bytes(head).ljust(base, b"\0") + bytes(body)


PLACE = satellite.Place(33.7405, -118.2610, 1.0)
EAST, NORTH = 383192.8, 3734097.8


def test_place_to_square():
    places = ((33.7405, -118.261), (-33.86, 151.21), (51.5, -0.12), (60.39, 5.32))
    paths = [satellite.square(satellite.Place(*p))[0] for p in places]
    assert [p.split("/", 1)[1] for p in paths] == ["11/S/LT", "56/H/LH", "30/U/XC", "32/V/KN"]
    zone, east, north = satellite.utm(48.8584, 2.2945)  # the published grid reference is 31 U DQ
    assert (zone, round(east), round(north)) == (31, 448252, 5411955)
    for bad in ((91, 0), (0, 200), (0, 0, 50), (float("nan"), 0)):
        with pytest.raises(DataError):
            satellite.Place(*bad)


def test_window_reads_the_right_pixels_and_few_bytes():
    rng = np.random.default_rng(1)
    full = rng.integers(0, 60_000, (900, 1100, 1), dtype=np.uint16)
    small = full[::2, ::2]
    data, asked = web({"x.tif": tiff([(full, 10.0, 256), (small, None, 128)])})
    cog = satellite.Cog(data, "x.tif")
    east, north = 300000 + 10 * 500, 3800040 - 10 * 300
    assert (cog.window(east, north, 400, 10)[..., 0] == full[280:320, 480:520, 0]).all()
    assert (cog.window(east, north, 400, 20)[..., 0] == small[140:160, 240:260, 0]).all()
    assert len(asked) <= 7  # one header, then only the tiles that cover the place
    with pytest.raises(DataError, match="outside"):
        cog.window(east + 90_000, north, 400, 10)
    for broken in (b"", b"II*\0" + b"\xff" * 60, b"<html>"):
        with pytest.raises(DataError):
            satellite.Cog(web({"x.tif": broken})[0], "x.tif")
    circle = bytearray(tiff([(full, 10.0, 256)]))
    count = struct.unpack_from("<H", circle, 8)[0]
    struct.pack_into("<I", circle, 10 + 12 * count, 8)  # the next level is this level
    with pytest.raises(DataError):
        satellite.Cog(web({"x.tif": bytes(circle)})[0], "x.tif")


def archive(passes):
    """passes: day -> (cloudy?, red, near infrared, written). A 100 km square kept small."""

    def listing(url):
        rows = "".join(
            f"<Key>sq/S2A_11SLT_{d:%Y%m%d}_0_L2A/SCL.tif</Key><LastModified>{w}</LastModified>"
            for d, (_, _, _, w) in passes.items()
            if f"%2F{d.year}%2F{d.month}%2F" in url
        )
        return f"<x>{rows}</x>".encode()

    pages = {"list-type": listing}
    for d, (cloudy, red, nir, _) in passes.items():
        flat = lambda v, t: np.full((3400, 4300, 1), v, t)  # noqa: E731
        scene = f"S2A_11SLT_{d:%Y%m%d}_0_L2A/"
        for band, v, kind in (("SCL", 9 if cloudy else 5, np.uint8), ("B04", red, np.uint16),
                              ("B08", nir, np.uint16)):  # fmt: skip
            pages[scene + band] = tiff([(flat(v, kind), 20.0, 1024)])
        pages[scene + "TCI"] = tiff([(np.full((3400, 4300, 3), 90, np.uint8), 20.0, 1024)])
    return pages


def test_satellite_series_skips_clouds_and_dates_pictures_honestly(home, monkeypatch):
    first = (TODAY.replace(day=1) - timedelta(days=1)).replace(day=1)
    days = [first + timedelta(days=n) for n in (2, 5, 8, 11)]
    fresh, rewritten = f"{days[1]}T23:00:00.000Z", f"{TODAY + timedelta(days=99)}T00:00:00.000Z"
    data, asked = web(archive({days[0]: (True, 1, 1, fresh), days[1]: (False, 2000, 4000, fresh),
                               days[2]: (False, 1000, 3000, rewritten),
                               days[3]: (False, 9, 9, fresh)}), monkeypatch)  # fmt: skip
    ask = dict(source="satellite", items={"aaa": dict(lat=33.7405, lon=-118.261, size_km=1)},
               start=str(first))  # fmt: skip
    got = tools.TOOLS["fetch_series"]("yard", measure="brightness", **ask)
    assert got["status"] == "ready" and got["series"]["readings"] == 1
    table, about = Workspace().load_series("yard")
    assert table["value"].iloc[0] == pytest.approx(0.15)  # the first two clear passes
    # its file was rewritten long after the pass, so three days after the pass is assumed
    assert table["known_at"].iloc[0].date() == min(days[2] + timedelta(days=3), TODAY)
    n = len(asked)
    tools.TOOLS["fetch_series"]("yard2", measure="greenness", **ask)
    assert len(asked) == n  # every measure was kept, so nothing is downloaded again
    green = Workspace().load_series("yard2")[0]["value"].iloc[0]
    assert green == pytest.approx((1 / 3 + 0.5) / 2)
    assert all("ont" == h["User-Agent"] for _, h in asked)


def test_picture_reaches_the_agent_and_its_reading_counts_from_now(home, monkeypatch):
    from mcp import Client

    from agent.server import build

    day = TODAY - timedelta(days=1)
    web(archive({day: (False, 1, 1, f"{day}T22:00:00.000Z")}), monkeypatch)

    async def talk():
        async with Client(build("proposer")) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            return names, await c.call_tool(
                "get_picture", dict(lat=33.7405, lon=-118.261, size_km=1)
            )

    names, answer = asyncio.run(talk())
    assert not names & team.ORCHESTRATOR_ONLY and "propose_idea" in names
    facts, image = json.loads(answer.content[0].text), answer.content[1]
    assert image.type == "image" and image.mime_type == "image/png"
    assert facts["taken_on"] == str(day) and "own risk" in facts["disclaimer"]

    note = dict(series="yard-full", symbol="aaa", seen="about half full", agent="eyes")
    old = tools.TOOLS["record_reading"](value=0.5, observed_on="2020-01-01",
                                        picture=facts["picture"], **note)  # fmt: skip
    assert old["readings"] == 1
    table, about = Workspace().load_series("yard-full")
    assert (datetime.now(UTC) - table["known_at"].iloc[0]).total_seconds() < 60
    assert "from the moment it was written" in about["notes"][0]
    other = dict(value=0.9, observed_on="2020-01-01") | note | dict(agent="someone-else")
    assert "another agent" in tools.TOOLS["record_reading"](**other)["error"]
    for bad in (dict(value=True), dict(value=float("nan")), dict(picture="../../x"),
                dict(observed_on=str(TODAY + timedelta(days=2)))):  # fmt: skip
        assert "error" in tools.TOOLS["record_reading"](
            **(note | dict(value=1.0, observed_on="2026-01-01") | bad))  # fmt: skip


# --- other sources -------------------------------------------------------------------------------


def fetched(source, item, measure=None, start="2026-01-05"):
    got = tools.TOOLS["fetch_series"]("x", source, {"AAA": item}, start, measure)
    assert got.get("status") == "ready", got
    return Workspace().load_series("x")[0]


def test_wikipedia_weeks(home, monkeypatch):
    days = pd.date_range("2026-01-05", periods=17)
    items = [dict(timestamp=f"{d:%Y%m%d}00", views=i) for i, d in enumerate(days)]
    _, asked = web({"wikimedia.org": dict(items=items)}, monkeypatch)
    t = fetched("wikipedia_views", "AC/DC (band)")
    assert list(t["value"]) == [21, 70]  # the unfinished third week is left out
    assert str(t["known_at"].iloc[0]) == "2026-01-14 00:00:00+00:00"
    assert "/AC%2FDC_%28band%29/daily/20260105/" in asked[0][0]


def test_short_volume_uses_the_last_day_of_each_week(home, monkeypatch):
    head = "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\r\n"
    row = lambda url: head + f"{url[-12:-4]}|AAA|25|0|100|B\r\n{url[-12:-4]}|NA|1|0|2|B\r\n1\r\n"  # noqa: E731
    pages = {"CNMSshvol20260109": 404, "cdn.finra.org": lambda url: row(url).encode()}
    _, asked = web(pages, monkeypatch)
    t = fetched("short_volume", "AAA")
    assert t["observed_on"].iloc[0] == "2026-01-16" and set(t["value"]) == {0.25}
    assert str(t["known_at"].iloc[0]) == "2026-01-16 23:00:00+00:00"  # 18:00 in New York
    assert len(asked) == len({u for u, _ in asked}) <= 53 * (TODAY.year - 2025)


def test_futures_wait_out_a_shutdown(home, monkeypatch):
    rows = [dict(report_date_as_yyyy_mm_dd=f"{d}T00:00:00.000", noncomm_positions_long_all="30",
                 noncomm_positions_short_all="10", open_interest_all="200")
            for d in ("2025-09-16", "2025-10-14")]  # fmt: skip
    web({"publicreporting": rows}, monkeypatch)
    t = fetched("futures_positions", "067651", start="2025-09-01")
    assert list(t["value"]) == [0.1, 0.1]
    assert [str(k.date()) for k in t["known_at"]] == ["2025-09-22", "2026-01-31"]


def test_ship_calls_are_read_page_by_page(home, monkeypatch):
    days = [str(d.date()) for d in pd.date_range("2026-01-05", periods=14)]

    def page(url):
        first = int(url.split("resultOffset=")[1].split("&")[0])
        rows = [dict(attributes=dict(date=d, n_total=2)) for d in days[first : first + 9]]
        return dict(features=rows, exceededTransferLimit=first + 9 < len(days))

    web({"arcgis": page}, monkeypatch)
    t = fetched("ship_calls", "chokepoint1")
    assert list(t["value"]) == [14, 14] and str(t["known_at"].iloc[0].date()) == "2026-01-26"


def test_news_tone_and_wrong_requests(home, monkeypatch):
    data = [dict(date=f"{d:%Y%m%d}T000000Z", value=-1.5)
            for d in pd.date_range("2026-01-05", periods=7)]  # fmt: skip
    web({"gdelt": dict(timeline=[dict(data=data)])}, monkeypatch)
    assert list(fetched("news", '"Test Co"', "tone")["value"]) == [-1.5]
    call = tools.TOOLS["fetch_series"]
    for args in (("y", "news", {"AAA": "x"}, "2026-01-01"),
                 ("y", "nope", {"AAA": "x"}, "2026-01-01"),
                 ("y", "wikipedia_views", {"AAA": "x"}, "2026-01-01", "tone"),
                 ("y", "ship_calls", {"AAA": "1' OR 1=1"}, "2026-01-01"),
                 ("y", "futures_positions", {"AAA": "' OR 1"}, "2026-01-01"),
                 ("y", "satellite", {"AAA": "here"}, "2026-01-01", "water"),
                 ("y", "wikipedia_views", {}, "2026-01-01"),
                 ("x", "news", {"AAA": "x"}, "2026-01-01", "tone")):  # fmt: skip
        assert "error" in call(*args), args


# --- the board and the team ----------------------------------------------------------------------


def propose(**changes):
    return tools.TOOLS["propose_idea"](**dict(
        agent="prices", title="Breakouts keep going", why="Buyers arrive late after a new high.",
        wrong_if="No gain against the market.", dataset="demo", idea="breakout",
        params=dict(hold_days=10)) | changes)  # fmt: skip


def test_an_idea_goes_from_proposal_to_paper_tracking(demo, monkeypatch):
    first = propose()
    assert first["state"] == "proposed" and "already on the board" in propose(agent="b")["error"]
    assert "error" in propose(params=dict(hold_days=0))
    assert "error" in propose(why="x", idea="momentum")
    assert "error" in tools.TOOLS["decide_idea"](first["id"], "track", "not tested yet, though")
    done = tools.TOOLS["run_proposal"](first["id"])
    assert done["evidence"]["verdict"] == "negative_in_backtest" and done["state"] == "closed"
    assert "error" in tools.TOOLS["decide_idea"](first["id"], "track", "I like it anyway a lot")

    # a rare signal has too few trades to judge, so only new prices can answer it
    rare = propose(idea="dip_in_uptrend", params=dict(min_drop=0.13, drop_days=3))["id"]
    assert tools.TOOLS["run_proposal"](rare)["evidence"]["verdict"] == "not_enough_data"
    assert (
        tools.TOOLS["decide_idea"](rare, "track", "Too few trades to judge.")["state"] == "tracking"
    )
    assert "no prices yet" in tools.TOOLS["check_tracked"](rare, "demo")["error"]
    # pretend it was frozen long ago: only what came after that day counts
    file = demo / "board.jsonl"
    file.write_text(file.read_text().replace(str(TODAY + timedelta(days=1)), "2025-01-02"))
    got = tools.TOOLS["check_tracked"](rare, "demo")
    assert got["period"]["first_test_session"] == "2025-01-02" and got["synthetic"]
    runs = pd.read_parquet(demo / "runs" / got["run"] / "trades.parquet")
    assert (runs["entry_session"] >= "2025-01-02").all()
    state = tools.TOOLS["list_board"]("tracking")["ideas"]
    assert len(state) == 1 and len(state[0]["checks"]) == 1
    assert tools.TOOLS["decide_idea"](rare, "close", "Done with this one.")["state"] == "closed"


def test_a_series_can_be_tested_and_counts_as_a_try(demo):
    ws, rng = Workspace(), np.random.default_rng(5)
    days = pd.date_range("2016-01-03", "2026-12-13", freq="7D")
    table = pd.concat([pd.DataFrame(dict(
        symbol=s, observed_on=days.strftime("%Y-%m-%d"), value=rng.normal(0, 1, len(days)),
        known_at=[(d + timedelta(days=2)).tz_localize("UTC").isoformat() for d in days]))
        for s in ("DEMOA", "DEMOB", "DEMOC")])  # fmt: skip
    ws.save_series("noise", table, source="made up", notes=["Random numbers."])
    x = propose(idea="public_signal", params=dict(series="noise", min_move=1.5, hold_days=5))
    got = tools.TOOLS["run_proposal"](x["id"])
    assert got["evidence"]["verdict"] in ("no_reliable_edge", "negative_in_backtest")
    assert got["evidence"]["trades"] > 30 and "Random numbers." in got["data_notes"]
    again = tools.TOOLS["test_idea"]("demo", "public_signal", params=dict(series="noise"))
    assert again["evidence"]["configurations_tried"] == 2
    seen = tools.TOOLS["screen_stocks"]("demo", "public_signal", params=dict(series="noise"))
    assert seen["evidence"]["run"] == again["run"]
    assert "no series" in propose(idea="public_signal", params=dict(series="none"))["error"]


def test_a_number_that_really_leads_the_price_is_found(demo):
    """The other side of 'no reliable edge': a planted, impossible oracle must be recognised."""
    ws = Workspace()
    history, rows = ws.load_dataset("demo").history, []
    market = history.series("DEMOMKT")
    for sym in ("DEMOA", "DEMOB", "DEMOC", "DEMOD"):
        s = history.series(sym)
        ahead = s.open[11:] / s.open[1:-10] - market.open[11:] / market.open[1:-10]
        for i in range(0, len(ahead), 5):  # known after the close, before the next open
            day = str(s.dates[i])
            known = f"{day}T23:00:00+00:00"
            rows.append(dict(symbol=sym, observed_on=day, known_at=known, value=ahead[i]))
    ws.save_series("oracle", pd.DataFrame(rows), source="made up", notes=[])
    params = dict(series="oracle", min_move=1.0, hold_days=10)
    got = tools.TOOLS["test_idea"]("demo", "public_signal", params=params)
    assert got["evidence"]["verdict"] == "positive_in_backtest"


def test_one_agent_cannot_flood_the_board(demo):
    got = [propose(params=dict(hold_days=d)) for d in range(5, 12)]
    assert ["error" in g for g in got] == [False] * board.MAX_OPEN_PER_AGENT + [True] * 2
    assert "id" in propose(agent="other", params=dict(hold_days=30))


def test_team_round(demo, capsys, monkeypatch):
    monkeypatch.setattr(team, "MADE_UP_ANGLES", tuple(team.LENSES))
    ran = []

    def run(command, prompt):
        ran.append(command)
        server = json.loads(command[command.index("--mcp-config") + 1])["mcpServers"]["ont"]
        if server["args"][-1] == "proposer":
            propose(agent=prompt.split("'")[1], params=dict(hold_days=len(prompt) % 60 + 5))
            return (0, "ok") if "'filings'" in prompt else (1, "out of budget")
        assert len([x for x in board.board(Workspace()).values() if x["state"] == "proposed"]) == 3
        return 0, "Nothing held up."

    assert team.team("demo", 3, 1, 0, 2, agents.Crew([("claude", None)], 0.5, run=run)) == 0
    out = capsys.readouterr().out
    assert "Nothing held up." in out and "satellite: did not finish (out of budget)" in out
    assert all(c[c.index("--max-budget-usd") + 1] == "0.50" for c in ran)
    assert [c[c.index("--tools") + 1] for c in ran] == ["WebSearch"] * 3 + [""]
    nobody = agents.Crew([("claude", None)], 1, run=lambda c, p: (1, "not signed in"))
    assert team.team("demo", 2, 0, 0, 1, nobody) == 1
    monkeypatch.setattr(agents, "ready", lambda a: ("plan", ""))
    assert cli(["team", "--dataset", "missing"]) == 1


def test_a_failed_test_is_not_proposed_again(demo):
    run = tools.TOOLS["test_idea"]("demo", "breakout", params=dict(hold_days=10))
    assert run["evidence"]["verdict"] == "negative_in_backtest"
    assert "already tested" in propose()["error"]
    assert "id" in propose(params=dict(hold_days=11))


def test_stocks_command_waits_for_the_limit(home, monkeypatch, capsys):
    from agent.__main__ import stocks

    late = dict(status="incomplete", reason="the provider's request limit was reached")
    made = dict(status="ready", dataset=dict(symbols=["A"], first_bar="x", last_bar="y"))
    answers, slept = [late | dict(files_ready=8), late | dict(files_ready=16), made], []
    monkeypatch.setitem(tools.TOOLS, "fetch_dataset", lambda *a: answers.pop(0))
    args = ("mine", ["A"], "2012-01-01", "SPY", False)
    assert stocks(*args, sleep=slept.append) == 0 and slept == [61, 61]
    monkeypatch.setitem(tools.TOOLS, "fetch_dataset", lambda *a: late | dict(files_ready=3))
    assert stocks(*args, sleep=slept.append) == 1 and "later" in capsys.readouterr().err
    monkeypatch.setitem(tools.TOOLS, "fetch_dataset", lambda *a: dict(error="no key"))
    assert stocks(*args) == 1


def test_every_new_answer_carries_the_disclaimer(home):
    for name in ("list_sources", "list_series", "list_board"):
        assert "own risk" in tools.TOOLS[name]()["disclaimer"]
    assert set(outside.SOURCES["satellite"].measures) == set(satellite.MEASURES)


# --- whole answers, and what a source refuses ----------------------------------------------------


def test_agents_get_whole_answers_whatever_the_person_has_set():
    line = agents.command("claude", "blind", 0.5)
    settings = json.loads(line[line.index("--settings") + 1])
    assert int(settings["env"]["MAX_MCP_OUTPUT_TOKENS"]) >= 25_000 and settings["disableAllHooks"]
    assert settings["env"]["CLAUDE_CODE_RETRY_WATCHDOG"] == "0"  # else it waits hours at a limit


@pytest.mark.parametrize("status, env, mine, said", [
    (dict(loggedIn=True, authMethod="claude.ai"), {}, {}, None),
    (dict(loggedIn=True, authMethod="claude.ai"), dict(ANTHROPIC_API_KEY="hidden"), {}, "unset"),
    (dict(loggedIn=True, authMethod="claude.ai"), {}, dict(env=dict(ANTHROPIC_API_KEY="hidden")),
     "settings.json"),
    (dict(loggedIn=True, authMethod="claude.ai"), {}, dict(apiKeyHelper="hidden"), "apiKeyHelper"),
    (dict(loggedIn=True, authMethod="api_key"), {}, {}, "billed per use"),
    (dict(loggedIn=False), {}, {}, "not signed in"),
])  # fmt: skip
def test_runs_stop_when_an_api_key_would_pay(status, env, mine, said, tmp_path, monkeypatch):
    for k in agents.PAID_PER_USE["claude"]:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    (tmp_path / "settings.json").write_text(json.dumps(mine))
    monkeypatch.setattr(agents, "_unfit", lambda *a: None)
    monkeypatch.setattr(agents.shutil, "which", lambda name: name)
    monkeypatch.setattr(agents, "ask_program", lambda *a: (0, json.dumps(status)))
    state, why = agents.ready("claude")
    assert state == "plan" and not why if said is None else said in why
    assert "hidden" not in why


def test_no_agent_starts_when_an_api_key_would_pay(demo, monkeypatch, capsys):
    import agent.__main__ as cli

    monkeypatch.setattr(agents, "ready", lambda a: ("per use", "an API key would pay."))
    monkeypatch.setattr(agents.Crew, "work", lambda *a: pytest.fail("an agent ran"))
    for cmd in ("team", "blind"):
        assert cli.main([cmd, "--dataset", "demo"]) == 1
    assert "before any agent ran" in capsys.readouterr().err


def test_a_later_round_waits_for_the_usage_limit(demo, monkeypatch):
    worked = iter([True, False, False, True, True])
    monkeypatch.setattr(team, "one_round", lambda *a: next(worked))
    naps = []
    crew = agents.Crew([("claude", None)], 1)
    assert team.team("demo", 2, 3, 0, 1, crew, sleep=naps.append) == 0
    assert naps.count(team.PAUSE_S) == 2


def test_news_waits_for_its_limit(home, monkeypatch):
    replies = [429, b"Please limit requests to one every 5 seconds",
               dict(timeline=[dict(data=[dict(date=f"202401{d:02}T000000Z", value=d)
                                         for d in range(1, 29)])])]  # fmt: skip
    web({"gdeltproject": lambda url: replies.pop(0)}, monkeypatch)
    got = tools.TOOLS["fetch_series"]("tone", "news", {"DAL": '"Delta Air Lines"'},
                                      "2024-01-01", "tone")  # fmt: skip
    assert got["status"] == "ready" and not replies
    web({"gdeltproject": 429}, monkeypatch)
    got = tools.TOOLS["fetch_series"]("tone2", "news", {"UPS": '"UPS"'}, "2024-01-01", "tone")
    assert got["status"] == "incomplete"


def test_codes_are_found_by_name(home, monkeypatch):
    _, asked = web({
        "ports_database": dict(features=[dict(attributes=dict(portid="port1", fullname="LA"))]),
        "chokepoints_database": dict(features=[]),
        "cftc": [dict(cftc_contract_market_code="085692", market_and_exchange_names="COPPER")],
    }, monkeypatch)  # fmt: skip
    find = tools.TOOLS["find_code"]
    assert find("ship_calls", "Los Angeles")["found"] == [dict(code="port1", name="LA")]
    assert find("futures_positions", "copper")["found"][0]["code"] == "085692"
    before = len(asked)
    assert "error" in find("news", "copper") and "error" in find("ship_calls", "x' OR 1=1")
    assert len(asked) == before


def test_stocks_leaves_out_what_the_provider_does_not_have(monkeypatch):
    import agent.__main__ as cli

    def fetch(name, symbols, *rest):
        if "GONE" in symbols:
            return dict(error="prices for GONE: not available (provider code 404)")
        if symbols == ["AAA"]:
            about = dict(symbols=symbols, first_bar="a", last_bar="b")
            return dict(status="ready", dataset=about)
        return dict(error="daily prices need TWELVEDATA_API_KEY")

    monkeypatch.setitem(cli.TOOLS, "fetch_dataset", fetch)
    assert cli.stocks("x", ["AAA", "gone"], "2012-01-01", "SPY", False) == 0
    assert cli.stocks("x", ["BBB"], "2012-01-01", "SPY", False) == 1


def test_a_refused_stock_is_left_out_and_every_result_says_so(home, monkeypatch, capsys):
    """One stock that the provider answers with status 400 must not stop the whole download."""
    import agent.__main__ as cli
    from agent.demo import make_demo

    table = pd.read_csv(Path(make_demo(Workspace(), "x") and home) / "datasets/x/prices.csv")

    def bars(url):
        sym = url.split("symbol=")[1].split("&")[0]
        if sym == "LEG":
            return 400
        rows = table[table["symbol"] == ("DEMOMKT" if sym == "SPY" else sym)]
        return dict(values=rows.drop(columns="symbol").rename(columns={"date": "datetime"})
                    .astype(str).to_dict("records"))  # fmt: skip

    monkeypatch.setenv("TWELVEDATA_API_KEY", "k")
    _, asked = web({"twelvedata": bars}, monkeypatch)
    assert cli.main(["stocks", "real", "DEMOA", "LEG", "DEMOB"]) == 0
    assert "left out, and noted in every result: LEG" in capsys.readouterr().out
    assert len(asked) == 4  # what was downloaded before LEG was not asked for again
    got = tools.TOOLS["test_idea"]("real", "breakout")
    assert any("1 of 3 wanted stocks are missing" in n and "LEG" in n for n in got["data_notes"])
    assert Workspace().load_dataset("real").about["left_out"] == ["LEG"]
    # when nearly everything is refused, something else is wrong: stop
    web({"symbol=SPY": bars, "twelvedata": 400}, monkeypatch)
    assert cli.main(["stocks", "none", "AA", "BB", "CC", "DD"]) == 1


def test_direction_one_buys_after_an_unusual_rise():
    """1 is for a reading unusually high, such as speculators who are unusually bullish."""
    rise, fall = readings([*CALM, 30]), readings([*CALM, 1])
    assert len(found(rise, direction=1)) == 1 and not found(fall, direction=1)
    assert found(rise) == found(rise, direction=1)  # and it is the default


def test_long_lists_stay_short_enough_to_arrive_whole():
    rows = [dict(n=i, text="x" * 1000) for i in range(50)]
    got = tools.fitting(rows)
    assert got == rows[: len(got)] and 10 < len(got) and len(json.dumps(got)) < 18_000
    assert tools.fitting([dict(text="x" * 50_000)])  # one row always comes


def test_every_idea_on_a_long_board_can_be_read(demo):
    """A long board must not be cut off: every idea on it has to be reachable."""
    ws, long = Workspace(), "A reason in many words. " * 60
    for i in range(30):
        board._write(ws, "proposed", f"id{i}", agent=f"a{i}", title=f"Idea {i}", why=long,
                     wrong_if=long, dataset="demo", symbols=[f"S{n}" for n in range(101)],
                     idea="breakout", params=None, grid=None, configurations=[{}])  # fmt: skip
        if i < 20:
            board._write(ws, "closed", f"id{i}", reason="no")
    seen, page, more = [], 1, True
    while more:
        got = tools.TOOLS["list_board"](page=page)
        assert len(json.dumps(got)) < 18_000 and got["total"] == 30
        seen, page, more = seen + [x["id"] for x in got["ideas"]], page + 1, got["more"]
    assert sorted(seen) == sorted(f"id{i}" for i in range(30)) and page > 2
    closed = tools.TOOLS["list_board"]("closed")
    assert len(closed["ideas"]) == 20 and not closed["more"]
    assert closed["ideas"][0]["stocks"] == 101
