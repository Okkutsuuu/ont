"""Immutable source snapshots: <dir>/manifest.json plus the untouched files it lists.

manifest.json: {"snapshot_id"?, "source"?, "url"?, "retrieved_at"?, "files": [{"path", "sha256",
"bytes"}], ...}. Every read recomputes sha256 and the byte count and refuses on any mismatch;
callers parse the verified bytes, never the path, so what is checked is what is used.

    python -m engine.snapshot make-manifest <dir> --source <name>   # write-once manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

MANIFEST = "manifest.json"


class SnapshotError(RuntimeError):
    """A snapshot or input file failed its checksum or is not covered by a manifest."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class InputRecord:
    path: str
    snapshot_id: str
    sha256: str
    bytes: int


@dataclass(frozen=True)
class Snapshot:
    snapshot_id: str
    root: Path
    files: dict[str, dict]
    problem: str = ""  # set when the manifest itself is unusable; every read then refuses

    def read_bytes(self, relpath: str) -> bytes:
        if self.problem:
            raise SnapshotError(f"refusing {relpath}: snapshot {self.snapshot_id} {self.problem}")
        entry = self.files.get(relpath)
        if entry is None:
            raise SnapshotError(f"{relpath} is not listed in the manifest of {self.snapshot_id}")
        data = (self.root / relpath).read_bytes()
        if len(data) != int(entry["bytes"]) or sha256_bytes(data) != entry["sha256"]:
            raise SnapshotError(
                f"checksum mismatch: refusing to load {relpath} from snapshot {self.snapshot_id}"
            )
        return data


def load_snapshot(directory: Path) -> Snapshot:
    root = Path(directory).resolve()
    manifest = json.loads((root / MANIFEST).read_text())
    files = {}
    for entry in manifest["files"]:
        rel = entry["path"]
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise SnapshotError(f"manifest path escapes the snapshot: {rel}")
        if not {"sha256", "bytes"} <= entry.keys():
            raise SnapshotError(f"manifest entry without sha256/bytes: {rel}")
        files[Path(rel).as_posix()] = entry
    return Snapshot(manifest.get("snapshot_id") or root.name, root, files)


class SnapshotStore:
    """All snapshots under a root directory (any folder holding a manifest.json)."""

    def __init__(self, root: Path):
        root = Path(root)
        if not root.is_dir():
            raise SnapshotError(f"snapshot dir not found: {root}")
        found = []
        for m in sorted(root.rglob(MANIFEST)):
            try:
                found.append(load_snapshot(m.parent))
            except (ValueError, KeyError, TypeError, SnapshotError) as err:
                bad = m.parent.resolve()
                found.append(Snapshot(bad.name, bad, {}, f"has an unusable manifest ({err})"))
        # deepest first, so a nested snapshot wins over its parent
        self.snapshots = sorted(found, key=lambda s: len(s.root.parts), reverse=True)

    def read_input(self, path: Path) -> tuple[bytes, InputRecord]:
        """Verified bytes of an input file, which must be listed in a snapshot manifest."""
        p = Path(path).resolve()
        for snap in self.snapshots:
            if p.is_relative_to(snap.root):
                rel = p.relative_to(snap.root).as_posix()
                data = snap.read_bytes(rel)
                return data, InputRecord(str(path), snap.snapshot_id, sha256_bytes(data), len(data))
        raise SnapshotError(
            f"refusing input {Path(path).name}: not inside any snapshot under the snapshot dir "
            "(create one with: python -m engine.snapshot make-manifest <dir> --source <name>)"
        )


def make_manifest(directory: Path, source: str, notes: str = "") -> Path:
    root = Path(directory)
    target = root / MANIFEST
    if target.exists():
        raise SnapshotError(f"{target} exists; snapshots are write-once")
    files = []
    for f in sorted(p for p in root.rglob("*") if p.is_file() and p.name != MANIFEST):
        data = f.read_bytes()
        files.append(
            {
                "path": f.relative_to(root).as_posix(),
                "sha256": sha256_bytes(data),
                "bytes": len(data),
            }
        )
    manifest = {
        "snapshot_id": root.resolve().name,
        "source": source,
        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "retrieval_method": "local files, manifest written by engine.snapshot make-manifest",
        "notes": notes,
        "files": files,
    }
    target.write_text(json.dumps(manifest, indent=2) + "\n")
    return target


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m engine.snapshot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make-manifest", help="write a write-once manifest.json for a folder")
    mk.add_argument("dir", type=Path)
    mk.add_argument("--source", required=True)
    mk.add_argument("--notes", default="")
    args = ap.parse_args(argv)
    print(make_manifest(args.dir, args.source, args.notes))


if __name__ == "__main__":
    main()
