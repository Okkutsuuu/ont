"""Blind practice: what an agent can see, how it is scored and what it may learn from. All data is
invented and no real agent runs."""

import asyncio
import json
import re
from datetime import date

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from agent import blind, tools
from agent.workspace import Workspace, WorkspaceError
from engine.prices import PriceHistory

SMALL = {"practice": 40, "check": 20, "final": 60}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("blind")
    with pytest.MonkeyPatch.context() as m:
        m.setenv("FIRM_ENGINE_HOME", str(folder))
        tools.TOOLS["demo_dataset"]()
        ws = Workspace()
        days = pd.date_range("2016-01-03", "2026-12-13", freq="7D")
        rng = np.random.default_rng(2)
        ws.save_series("views", pd.concat([pd.DataFrame(dict(
            symbol=s, observed_on=days.strftime("%Y-%m-%d"), value=rng.normal(50, 5, len(days)),
            known_at=[(d + pd.Timedelta(days=2)).tz_localize("UTC").isoformat() for d in days]))
            for s in ws.load_dataset("demo").symbols]), source="wikipedia_views", notes=[],
            synthetic=True)  # fmt: skip
        yield ws


def exam(ws, **sizes):
    folder = blind.make_exam(ws, "demo", ["views"], 20, 1, SMALL | sizes)
    return folder, json.loads((folder / "exam.json").read_text())["questions"]


def reader(chance):
    """A stand-in agent: reads its ticket like a real one and answers by a rule on the facts."""

    def agent(prompt):
        found = re.search(r"Ticket: ([0-9a-f]{32})", prompt)
        if not found:
            return 0, "Follow the hidden sign."
        page, answers, more, codes = 1, [], True, []
        while more:
            got = blind.blind_questions(found[1], page)
            answers += [dict(question=q["question"], reason="", ticker_guess="",
                             chance=chance(q, prompt)) for q in got["questions"]]  # fmt: skip
            page, more = page + 1, got["more"]
            codes.append(got["page_code"])
        assert blind.blind_submit(found[1], answers, codes) == dict(received=len(answers))
        return 0, "done"

    return agent


def test_a_question_shows_no_name_date_or_price(world):
    folder, questions = exam(world)
    for q in questions:
        text = json.dumps(q["facts"])
        assert not re.search(r"DEMO|20[12]\d-|excess|entry", text)
        assert (
            len(q["facts"]["public_numbers_last_6_readings_in_standard_deviations_from_usual"]) == 1
        )
    # the same shape at ten times the price, with ten times the wobble, is the same question
    d = world.load_dataset("demo")
    seen = blind.facts(d, {}, "DEMOA", date(2020, 6, 1))
    table = pd.read_csv(world.home / "datasets" / "demo" / "prices.csv", parse_dates=["date"])
    cols = ["open", "high", "low", "close"]
    table.loc[table["symbol"] == "DEMOA", cols] *= 10
    scaled = type(d)(d.name, d.about, PriceHistory(table), d.insider_buys)
    assert blind.facts(scaled, {}, "DEMOA", date(2020, 6, 1)) == seen
    # and nothing after the day reaches it
    table.loc[table["date"] > "2020-06-01", cols] *= 3
    late = d.insider_buys.assign(accepted_at=pd.Timestamp("2020-06-02", tz="UTC"))
    future = type(d)(d.name, d.about, PriceHistory(table), pd.concat([d.insider_buys, late]))
    assert blind.facts(future, {}, "DEMOA", date(2020, 6, 1)) == seen
    assert blind.chart(future, "DEMOA", date(2020, 6, 1)) == blind.chart(
        scaled, "DEMOA", date(2020, 6, 1))  # fmt: skip


def test_the_three_periods_do_not_touch(world):
    _, questions = exam(world)
    span = {s: [q["day"] for q in questions if q["set"] == s] for s in blind.SETS}
    assert {s: len(v) for s, v in span.items()} == SMALL
    gap = lambda a, b: (date.fromisoformat(b) - date.fromisoformat(a)).days  # noqa: E731
    assert gap(max(span["practice"]), min(span["check"])) >= 28  # 20 trading days settled
    assert gap(max(span["check"]), min(span["final"])) >= 28


def test_a_blind_agent_gets_two_tools_and_the_pictures(world):
    from mcp import Client

    from agent.server import build

    folder, questions = exam(world)
    Image.new("RGB", (9, 9)).save(folder / f"{questions[0]['id']}-place.png")
    key = "a" * 32
    ids = [q["id"] for q in questions[:6]]
    (folder / f"{key}.ticket.json").write_text(json.dumps(dict(questions=ids)))

    async def talk():
        async with Client(build("blind")) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            return names, (await c.call_tool("blind_questions", dict(ticket=key))).content

    names, parts = asyncio.run(talk())
    assert names == {"blind_questions", "blind_submit"}
    assert [p.type for p in parts].count("image") == 6  # five charts and one place
    assert json.loads(parts[-1].text) == dict(more=True, page_code=blind._page_code(key, 1))
    assert not re.search(r"DEMO|\.png|/tmp", " ".join(p.text for p in parts if p.type == "text"))

    full = [dict(question=i, chance=50) for i in ids]
    codes = [blind._page_code(key, 1), blind._page_code(key, 2)]
    assert "cut off" in blind.blind_submit(key, full, codes[:1])["error"]  # saw one page of two
    for bad in (full[:5], [*full[:5], dict(question=ids[5], chance=101)], [dict(question="x")]):
        assert "error" in blind.blind_submit(key, bad, codes)
    assert blind.blind_submit(key, full, codes) == dict(received=6)
    assert "already" in blind.blind_submit(key, full, codes)["error"]
    assert "error" in blind.blind_questions("../../x") and "error" in blind.blind_questions(
        "b" * 32
    )


def test_score_leaves_out_recognised_stocks():
    asked = [dict(id=str(i), symbol="BRK.B", day="2020-01-01", entry="2020-01-02", excess=x)
             for i, x in enumerate((0.1, -0.1, 0.2, 0.1))]  # fmt: skip
    said = {"0": dict(chance=0.8, ticker=""), "1": dict(chance=0.2, ticker="KO"),
            "2": dict(chance=1.0, ticker="brk-b")}  # fmt: skip
    got = blind.score(asked, said)
    assert (got["answered"], got["no_answer"], got["recognised"], got["counted"]) == (3, 1, 1, 2)
    assert got["gain"] == pytest.approx(0.25 - 0.04) and got["right"] == 1.0
    assert got["evidence"]["verdict"] == "not_enough_data"
    assert blind.score(asked, {})["gain"] is None


def test_lessons_are_kept_only_when_they_help(world):
    truth = {}

    def oracle(q, prompt):
        """Knows the answers, but only uses them once it has the coach's lessons."""
        if not truth or q["question"] not in truth:
            for f in (world.home / "blind").glob("*/exam.json"):
                truth.update({x["id"]: x["excess"] for x in json.loads(f.read_text())["questions"]})
        if "hidden sign" not in prompt:
            return 50
        return 90 if truth[q["question"]] > 0 else 10

    said = []
    args = ("demo", ["views"], 1, 20, 1)
    assert blind.train(*args, reader(oracle), SMALL, said.append) == 0
    text = "\n".join(said)
    assert "kept for now" in text and "positive in backtest" in text and "rehearsal" in text
    assert "own risk" in text
    assert blind.proven_lessons(world) is None  # made-up prices prove nothing
    result = max((world.home / "blind").glob("*/result.json"))
    proven = json.loads(result.read_text()) | dict(synthetic=False)
    result.write_text(json.dumps(proven))
    assert blind.proven_lessons(world) == "Follow the hidden sign."
    result.unlink()

    said.clear()
    worse = lambda q, prompt: 95 if "hidden sign" in prompt else 50  # noqa: E731
    assert blind.train("demo", ["views"], 1, 20, 2, reader(worse), SMALL, said.append) == 0
    text = "\n".join(said)
    assert "thrown away" in text and "opened 2 times" in text and "no reliable edge" in text
    assert blind.train(*args, lambda p: (1, "not signed in"), SMALL, said.append,
                       sleep=lambda s: None) == 1  # fmt: skip


def test_wrong_requests(world):
    assert blind.usable_series(world, "demo") == ["views"]
    with pytest.raises(WorkspaceError, match="no series"):
        blind.make_exam(world, "demo", ["none"], 20, 1, SMALL)
    world.add_judged("eyes", dict(symbol="DEMOA", observed_on="2026-01-01", value=1.0))
    with pytest.raises(WorkspaceError, match="no past"):
        blind.make_exam(world, "demo", ["eyes"], 20, 1, SMALL)


def test_places_are_turned_the_same_way_for_both_years():
    img = Image.new("RGB", (320, 320), "white")
    img.putpixel((0, 0), (255, 0, 0))
    corners = set()
    for turn in range(8):
        a = blind.hide_place(blind._png(img), turn)
        assert a.tobytes() == blind.hide_place(blind._png(img), turn).tobytes()
        corners.add((tuple(np.argwhere(np.asarray(a)[..., 1] == 0)[0]), turn // 4 % 2))
    assert len(corners) == 8


def test_a_long_run_continues_where_it_stopped(world):
    said, count = [], dict(n=0)
    good = reader(lambda q, prompt: 50)

    def tires(prompt):
        """A plan's limit is reached in the middle of round 2 and lasts longer than we wait."""
        count["n"] += 1
        return good(prompt) if count["n"] <= 6 else (1, "usage limit reached")

    naps = []
    args = ("demo", ["views"], 3, 20, 7)
    assert blind.train(*args, tires, SMALL, said.append, 2, True, naps.append) == 1
    assert len(naps) == blind.PAUSES and "same command continues" in said[-1]
    folder = max((world.home / "blind").glob("*/state.json")).parent
    looks = (world.home / "blind" / "finals.jsonl").read_text().count("\n")

    said.clear()
    assert blind.train(*args, good, SMALL, said.append, 2, False) == 0
    text = "\n".join(said)
    assert "stopped after round 1 of 3" in text and "Round 2 of 3" in text
    assert "Round 1 of 3" not in text and "stays closed" in text
    assert (world.home / "blind" / "finals.jsonl").read_text().count("\n") == looks
    assert not (folder / "result.json").exists()
    state = json.loads((folder / "state.json").read_text())
    assert blind._unfinished(world, state["request"] | {"agent": "codex"}, None) is None
    del state["request"]["agent"]  # as saved when only Claude could take the test
    (folder / "state.json").write_text(json.dumps(state))
    said.clear()
    assert blind.train(*args, good, SMALL, said.append) == 0  # only the final test is left
    assert "Round" not in "\n".join(said) and (folder / "result.json").exists()


def test_more_questions_than_days_are_still_different(world, monkeypatch):
    monkeypatch.setattr(blind, "facts", lambda *a: {})
    monkeypatch.setattr(blind, "chart", lambda *a: b"")
    _, questions = exam(world, practice=2500)
    practice = [(q["day"], q["symbol"]) for q in questions if q["set"] == "practice"]
    assert len(practice) > 2000 and len(set(practice)) == len(practice)


@pytest.mark.parametrize("guess, hit", [
    ("AAPL", True), ("AAPL (Apple)", True), ("Apple", True), ("NASDAQ:AAPL", True), ("", False),
    ("Probably AAPL", True), ("MSFT", False), ("an Inc", False), ("pineapple", False)])  # fmt: skip
def test_a_recognised_stock_is_noticed_however_it_is_written(guess, hit):
    assert blind._same(guess, "AAPL", "Apple Inc.") == hit


def test_sister_shares_and_years_are_recognised():
    assert blind._same("GOOG", "GOOGL") and blind._same("BRK B", "BRK.B", "")
    asked = [dict(id="0", symbol="AAA", day="2021-05-03", entry="2021-05-04", excess=0.1)]
    assert blind.score(asked, {"0": dict(chance=0.9, ticker="", year="2021")})["recognised"] == 1
    assert blind.score(asked, {"0": dict(chance=0.9, ticker="", year="2020")})["recognised"] == 0


def test_always_yes_earns_nothing_on_past_winners(world):
    """Stocks picked today are past winners. Against their own average, a constant yes is zero."""
    d = world.load_dataset("demo")
    average = blind.average_return(d.history, d.symbols)
    day = date(2021, 6, 1)
    got = [blind._outcome(d, s, day, 20, average)["excess"] for s in d.symbols]
    assert sum(got) == pytest.approx(0, abs=1e-9)
    good = dict(verdict="positive_in_backtest", meaning="")
    assert blind._calibrated(good, -0.01)["verdict"] == "no_reliable_edge"
    assert blind._calibrated(good, 0.01)["verdict"] == "positive_in_backtest"


def test_two_series_of_one_source_are_both_shown(world):
    d = world.load_dataset("demo")
    table, about = world.load_series("views")
    got = blind.facts(d, {"a": (table, about), "b": (table, about)}, "DEMOA", date(2021, 6, 1))
    assert [len(v) for k, v in got.items() if k.startswith("public_numbers")] == [2]


def test_the_coach_never_sees_a_recognised_stock():
    q = dict(id="0", symbol="AAPL", company="Apple Inc.", day="2021-05-03", excess=0.1, facts={})
    a = dict(chance=0.9, reason="", ticker="", year="")
    assert blind._results([q], {"0": a})
    assert not blind._results([q], {"0": a | dict(ticker="Apple")})
    assert not blind._results([q], {"0": a | dict(year="2021")})


def test_the_orchestrator_tests_only_through_the_board():
    from mcp import Client

    from agent.server import build

    async def names(role):
        async with Client(build(role)) as c:
            return {t.name for t in (await c.list_tools()).tools}

    got = asyncio.run(names("orchestrator"))
    assert "test_idea" not in got and "run_proposal" in got
    assert "test_idea" in asyncio.run(names("all"))


def test_leaning_no_everywhere_is_not_skill():
    """Saying 47 to nearly everything is right as often as stocks lag the average: 60% here."""
    asked = [dict(id=str(i), symbol="AAA", day="2025-01-01", entry=f"2025-{i % 12 + 1:02d}-02",
                  excess=-0.01 if i % 5 < 3 else 0.015) for i in range(300)]  # fmt: skip
    lean = blind.score(asked, {q["id"]: dict(chance=0.47, ticker="") for q in asked})
    assert lean["right"] == pytest.approx(0.6)
    assert lean["gain"] == pytest.approx(0) and lean["ranked"] == 0.5
    sees = blind.score(asked, {q["id"]: dict(chance=0.45 if q["excess"] < 0 else 0.5, ticker="")
                               for q in asked})  # fmt: skip
    assert sees["gain"] > 0 and sees["ranked"] == 1.0
