"""Datasets, saved runs and the record of ideas tried, in one local folder.

    <home>/datasets/<name>/   prices.csv, insider_buys.csv?, about.json, manifest.json (write-once)
    <home>/imports/           price files you put there yourself
    <home>/cache/             downloads of today, so an interrupted fetch can continue
    <home>/runs/<run>/        summary.json, trades/equity/folds.parquet, audit.jsonl
    <home>/series/<name>/     readings.csv, about.json, manifest.json (write-once)
    <home>/judged/            readings an agent wrote down from a picture or text, append-only
    <home>/pictures/          satellite pictures fetched for an agent to look at
    <home>/board.jsonl        ideas proposed, tested and tracked by a team of agents, append-only
    <home>/blind/<exam>/      blind practice: questions with their answers, tickets, result
    <home>/tried.jsonl        every configuration tested, with its stocks

<home> is $FIRM_ENGINE_HOME, $ONT_HOME or ~/.firm-engine. Every load re-checks the sha256 in the
manifest.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from engine.guards import Guard
from engine.ideas import INSIDER_COLUMNS, READING_COLUMNS
from engine.metrics import judge
from engine.prices import PRICE_COLUMNS, PriceHistory, load_prices
from engine.research import Study
from engine.snapshot import SnapshotStore, make_manifest

NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,59}")
JUDGED_NOTE = ("Readings written down by an AI. Each counts from the moment it was written, so "
               "only purchases after that are tested.")  # fmt: skip
NO_CUT = Guard("dataset", date.max, date.max)


class WorkspaceError(ValueError):
    """A missing or badly named dataset, run or file. The message is safe to show."""


@dataclass(frozen=True)
class Dataset:
    name: str
    about: dict
    history: PriceHistory
    insider_buys: pd.DataFrame | None

    @property
    def symbols(self) -> list[str]:
        return self.about["symbols"]

    @property
    def benchmark(self) -> str | None:
        return self.about["benchmark"]


def check_name(name: str) -> str:
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise WorkspaceError("a name uses lower-case letters, digits, - and _ (at most 60)")
    return name


class Workspace:
    def __init__(self, home: Path | str | None = None):
        named = os.environ.get("FIRM_ENGINE_HOME") or os.environ.get("ONT_HOME")
        self.home = Path(home or named or Path.home() / ".firm-engine")
        if not self.home.exists():  # nobody else on this computer has to read it
            self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
        for part in (
            "datasets",
            "imports",
            "cache",
            "runs",
            "series",
            "judged",
            "pictures",
            "blind",
        ):
            (self.home / part).mkdir(parents=True, exist_ok=True)

    # --- datasets -------------------------------------------------------------------------------

    def datasets(self) -> list[dict]:
        return [json.loads(p.read_text())
                for p in sorted((self.home / "datasets").glob("*/about.json"))]  # fmt: skip

    def save_dataset(self, name: str, prices: pd.DataFrame, *, symbols: list[str],
                     benchmark: str | None, source: str, insider_buys: pd.DataFrame | None = None,
                     synthetic: bool = False, notes: list[str] | None = None,
                     left_out: list[str] | None = None) -> dict:  # fmt: skip
        folder = self.home / "datasets" / check_name(name)
        if folder.exists():
            raise WorkspaceError(f"dataset {name} exists; datasets never change, pick a new name")
        data = prices[PRICE_COLUMNS].to_csv(index=False).encode()
        table = load_prices(data, "prices.csv", NO_CUT)  # refuse now what a test would refuse
        missing = sorted({*symbols, *([benchmark] if benchmark else [])} - set(table["symbol"]))
        if missing:
            raise WorkspaceError(f"no prices for {missing}")
        about = dict(
            dataset=name, symbols=sorted(set(symbols)), benchmark=benchmark, source=source,
            synthetic=synthetic, first_bar=str(table["date"].min().date()),
            last_bar=str(table["date"].max().date()), insider_purchases=None
            if insider_buys is None else len(insider_buys),
            created_at=datetime.now(UTC).isoformat(timespec="seconds"), notes=notes or [],
            split_adjusted=not source.startswith("imported"), left_out=left_out or [],
        )  # fmt: skip
        building = folder.with_name(f".{name}.{os.getpid()}")
        building.mkdir()
        try:
            (building / "prices.csv").write_bytes(data)
            if insider_buys is not None:
                insider_buys[INSIDER_COLUMNS].to_csv(building / "insider_buys.csv", index=False)
            (building / "about.json").write_text(json.dumps(about, indent=2) + "\n")
            make_manifest(building, source=source)
            building.rename(folder)
        finally:
            shutil.rmtree(building, ignore_errors=True)
        return about

    def load_dataset(self, name: str) -> Dataset:
        folder = self.home / "datasets" / check_name(name)
        if not (folder / "about.json").is_file():
            raise WorkspaceError(f"no dataset called {name}")
        store = SnapshotStore(folder)

        def read(file: str) -> bytes:
            return store.read_input(folder / file)[0]

        about = json.loads(read("about.json"))
        buys = None
        if about["insider_purchases"] is not None:
            buys = pd.read_csv(io.BytesIO(read("insider_buys.csv")), dtype={"owner": str})
            buys["accepted_at"] = pd.to_datetime(buys["accepted_at"], utc=True, format="ISO8601")
        table = load_prices(read("prices.csv"), "prices.csv", NO_CUT)
        # datasets saved before this was written down came from the same two adjusted sources
        adjusted = about.get("split_adjusted", not about["source"].startswith("imported"))
        return Dataset(name, about, PriceHistory(table, split_adjusted=adjusted), buys)

    def import_file(self, file: str) -> pd.DataFrame:
        """A CSV or parquet the user put in <home>/imports (nothing outside that folder)."""
        root = (self.home / "imports").resolve()
        path = (root / file).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise WorkspaceError(f"put the file in {root} and give its name")
        return load_prices(path.read_bytes(), path.name, NO_CUT)

    # --- readings -------------------------------------------------------------------------------

    def series(self) -> list[dict]:
        out = [json.loads(p.read_text())
               for p in sorted((self.home / "series").glob("*/about.json"))]  # fmt: skip
        for p in sorted((self.home / "judged").glob("*.jsonl")):
            if not (rows := read_lines(p)):
                continue
            out.append(dict(series=p.stem, source="written down by an agent",
                            symbols=sorted({r["symbol"] for r in rows}), readings=len(rows),
                            synthetic=False, first=rows[0]["observed_on"],
                            last=rows[-1]["observed_on"], notes=[JUDGED_NOTE]))  # fmt: skip
        return out

    def save_series(self, name: str, table: pd.DataFrame, *, source: str, notes: list[str],
                    synthetic: bool = False, items: dict | None = None) -> dict:  # fmt: skip
        folder = self.home / "series" / check_name(name)
        if folder.exists() or (self.home / "judged" / f"{name}.jsonl").exists():
            raise WorkspaceError(f"series {name} exists; pick a new name")
        table = table[READING_COLUMNS].dropna().sort_values(["symbol", "observed_on"])
        if table.empty:
            raise WorkspaceError("no readings to save")
        about = dict(series=name, source=source, symbols=sorted(set(table["symbol"])),
                     readings=len(table), synthetic=synthetic,
                     first=str(table["observed_on"].min()),
                     last=str(table["observed_on"].max()),
                     created_at=datetime.now(UTC).isoformat(timespec="seconds"),
                     notes=notes, items=items or {})  # fmt: skip
        building = folder.with_name(f".{name}.{os.getpid()}")
        building.mkdir()
        try:
            table.to_csv(building / "readings.csv", index=False)
            (building / "about.json").write_text(json.dumps(about, indent=2) + "\n")
            make_manifest(building, source=source)
            building.rename(folder)
        finally:
            shutil.rmtree(building, ignore_errors=True)
        return about

    def load_series(self, name: str) -> tuple[pd.DataFrame, dict]:
        """(readings with a `series` column, what the series is)"""
        folder, judged = self.home / "series" / check_name(name), self.home / "judged"
        if (folder / "about.json").is_file():
            read = SnapshotStore(folder).read_input
            about = json.loads(read(folder / "about.json")[0])
            table = pd.read_csv(io.BytesIO(read(folder / "readings.csv")[0]))
        elif (judged / f"{name}.jsonl").is_file():
            about = next(s for s in self.series() if s["series"] == name)
            table = pd.DataFrame(read_lines(judged / f"{name}.jsonl"))[READING_COLUMNS]
        else:
            raise WorkspaceError(f"no series called {name}")
        table["known_at"] = pd.to_datetime(table["known_at"], utc=True, format="ISO8601")
        return table.assign(series=name), about

    def add_judged(self, name: str, row: dict) -> int:
        """Append one reading made by an agent. It counts as known from now, never earlier: an AI
        that looks at an old picture may already know what the stock did next."""
        if (self.home / "series" / check_name(name)).exists():
            raise WorkspaceError(f"series {name} was downloaded; pick another name")
        file = self.home / "judged" / f"{name}.jsonl"
        if any(x.get("agent") != row["agent"] for x in read_lines(file)[:1]):
            raise WorkspaceError(f"series {name} is another agent's; pick another name")
        append_line(file, row | dict(known_at=datetime.now(UTC).isoformat()))
        return len(read_lines(file))

    # --- ideas tried ----------------------------------------------------------------------------

    def tries(self, made_up: bool) -> set[str]:
        """Every different test so far. All stock lists count: trying new lists until one works
        is luck too. Tests on made-up prices are counted apart from real ones."""
        file, seen = self.home / "tried.jsonl", set()
        for r in read_lines(file):
            if r.get("made_up", all(x.startswith("DEMO") for x in r["symbols"])) == made_up:
                seen.add(_key(r["idea"], r["params"], r.get("dataset"), r.get("setup")))
        return seen

    def record_tried(self, dataset: str, made_up: bool, idea: str, configs: list[dict],
                     setup: list) -> int:  # fmt: skip
        """Write the tests down before they run; returns how many earlier ones there are."""
        now, before = {_key(idea, c, dataset, setup) for c in configs}, self.tries(made_up)
        for c in configs:
            if _key(idea, c, dataset, setup) not in before:
                append_line(self.home / "tried.jsonl", dict(
                    idea=idea, params=c, dataset=dataset, setup=setup, made_up=made_up,
                    symbols=[]))  # fmt: skip
        return len(before - now)

    def looks(self) -> int:
        """How often tracked ideas were looked at on new prices, closed ones included; an idea
        that was not checked yet counts once."""
        file, seen = self.home / "board.jsonl", {}
        for e in read_lines(file):
            if e["event"] == "tracking":
                seen.setdefault(e["id"], 0)
            elif e["event"] == "checked":
                seen[e["id"]] = seen.get(e["id"], 0) + 1
        return sum(max(1, n) for n in seen.values())

    # --- runs -----------------------------------------------------------------------------------

    def save_run(self, study: Study, extra: dict) -> dict:
        now = datetime.now(UTC)
        run_id = f"{now:%Y%m%dT%H%M%S%f}-{study.summary['idea']}"
        summary = dict(run=run_id, created_at=now.isoformat(timespec="seconds"), **extra,
                       **study.summary)  # fmt: skip
        building = self.home / "runs" / f".{run_id}"
        building.mkdir()
        try:
            study.trades.to_parquet(building / "trades.parquet", index=False)
            study.equity.to_parquet(building / "equity.parquet", index=False)
            study.folds.to_parquet(building / "folds.parquet", index=False)
            study.audit.write_jsonl(building / "audit.jsonl")
            (building / "summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n"
            )
            building.rename(self.home / "runs" / run_id)
        finally:
            shutil.rmtree(building, ignore_errors=True)
        return summary

    def runs(self) -> list[dict]:
        """Newest first. An old verdict is judged again with every try made since."""
        out = [json.loads(p.read_text()) for p in
               sorted((self.home / "runs").glob("[0-9]*/summary.json"), reverse=True)]  # fmt: skip
        count = {(kind, False): len(self.tries(kind)) for kind in (True, False)}
        count |= dict.fromkeys(((True, True), (False, True)), self.looks())
        for r in out:
            old = r["evidence"]
            now = count[r["synthetic"], old.get("tracking", False)]
            r["evidence"] = judge(old, max(now, old["configurations_tried"]))
        return out

    def run(self, run_id: str) -> dict:
        folder = self.run_folder(run_id)
        return next(r for r in self.runs() if r["run"] == folder.name)

    def run_folder(self, run_id: str) -> Path:
        if not isinstance(run_id, str) or not re.fullmatch(r"[0-9T]+-[a-z_]+", run_id):
            raise WorkspaceError("that is not a run id")
        folder = self.home / "runs" / run_id
        if not (folder / "summary.json").is_file():
            raise WorkspaceError(f"no run called {run_id}")
        return folder


def append_line(file: Path, row: dict) -> None:
    """One write per line, so agents working at the same time do not mix their lines."""
    line = (json.dumps(row, allow_nan=False) + "\n").encode()
    fd = os.open(file, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        size = os.fstat(fd).st_size
        if size and os.pread(fd, 1, size - 1) != b"\n":  # the computer stopped halfway a line
            line = b"\n" + line
        os.write(fd, line)
    finally:
        os.close(fd)


def read_lines(file: Path) -> list[dict]:
    """The rows of such a file. Half a line, from a computer that stopped while writing, is left
    out: it must not take the whole record with it."""
    out = []
    for line in file.read_bytes().split(b"\n") if file.exists() else []:
        with contextlib.suppress(ValueError):
            row = json.loads(line)
            if isinstance(row, dict):
                out.append(row)
    return out


def terminal_safe(text: str) -> str:
    """Words from an agent or a web page may not steer the terminal: colours pass, no other code."""
    return re.sub(r"\x1b(?!\[[0-9;]*m)|[\x00-\x08\x0b-\x1a\x1c-\x1f\x7f-\x9f]", "", text)


def _key(idea: str, params: dict, dataset: str | None, setup: list | None) -> str:
    return json.dumps([idea, params, dataset, setup], sort_keys=True)
