"""Append-only audit log: every decision and every rejected action, with its reason."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

LABEL = "backtest"


class Audit:
    def __init__(self) -> None:
        self.records: list[dict] = []

    def log(self, kind: str, **fields) -> dict:
        rec = {"seq": len(self.records), "kind": kind, "label": LABEL, **fields}
        self.records.append(rec)
        return rec

    def reject(self, action: str, reason: str, **fields) -> dict:
        return self.log("rejected", action=action, reason=reason, **fields)

    def rejections(self, reason_prefix: str = "") -> list[dict]:
        return [
            r for r in self.records
            if r["kind"] == "rejected" and r["reason"].startswith(reason_prefix)
        ]  # fmt: skip

    def write_jsonl(self, path: Path) -> None:
        """Strict RFC 8259 JSON lines: NaN and +/-inf are written as null."""
        with open(path, "w") as f:
            for rec in self.records:
                f.write(json.dumps(_finite(rec), allow_nan=False, default=str) + "\n")


def _finite(x):
    """x with every non-finite float (numpy floats included), in dicts and lists, as None."""
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_finite(v) for v in x]
    if isinstance(x, float | np.floating) and not math.isfinite(x):
        return None
    return x
