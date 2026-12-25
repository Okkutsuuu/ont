"""Pictures made of characters: the logo, the arcs, price lines and strips of wins and losses.

Lines are braille, two by four dots and one colour a cell. The logo is in wordmark.py; nothing else
knows what it looks like. The O of the name is the logo, so a screen shows one of the two.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from rich.text import Text

from ontivum import wordmark

BLUE, RED, MIDDLE = "#3D6BFF", "#E5173A", "#F4F6FF"
WHITE, NORMAL, LABEL, DIM = "#FFFFFF", "#C3C9D6", "#9AA1B2", "#6D7486"
SELECTED = RULE = "#2B2F3A"
EXPERIMENT = (  # "This is an experiment."
    "⠛⠛⣿⠛⠛⠁⣿⠀⣀⠀⠀⠘⠃⠀⠀⣀⠀⠀⠀⠀⠀⠛⠀⠀⢀⠀⠀⠀⠀⠀⠀⠀⣀⠀⠀⠀⠀⢀⡀⠀⠀⠀⠀⠀⠀⣀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⡀⠀⠀⠀⠀⡀⠀⠀⠀⠀⢀⠀⠘⠃⠀⠀⠀⡀⠀⢀⡀⠀⠀⠀⢀⡀⠀⠀⠀⠀⣀⠀⠀⢀⣶⠀⠀⠀",
    "⠀⠀⣿⠀⠀⠀⣿⠏⠉⣿⠀⢸⡇⠰⣯⣉⡛⠀⠀⠀⠀⣿⠀⢾⣍⣙⠁⠀⠀⠀⠘⣋⣉⣻⡄⢸⡟⠉⢹⡇⠀⠀⠀⢰⣟⣉⣻⡆⠈⢳⣤⡞⠁⢸⡿⠋⠙⣷⠀⣴⣋⣉⣻⡄⢸⡟⠉⠁⢸⡇⠀⣿⠋⢹⣿⠉⢹⡆⢀⣾⣉⣙⣧⠀⣿⠋⠉⣿⠀⠉⣿⠉⠀⠀",
    "⠀⠀⣿⠀⠀⠀⣿⠀⠀⣿⠀⢸⡇⠠⣄⣉⣿⠂⠀⠀⠀⣿⠀⢤⣈⣹⡇⠀⠀⠀⢾⣍⣉⣿⡇⢸⡇⠀⢸⡇⠀⠀⠀⠸⣯⣉⣩⠁⢀⡾⠛⢧⡀⢸⣷⣄⣠⡿⠀⠻⣍⣉⣭⠀⢸⡇⠀⠀⢸⡇⠀⣿⠀⢸⣿⠀⢸⡇⠈⢿⣍⣉⡍⠀⣿⠀⠀⣿⠀⠀⣿⣀⠀⣤",
    "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠉⠀⠀⠀⠀⠀⠀⠀⠀⠈⠀⠀⠀⠀⠀⠀⠈⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠉⠀⠀⠀⠀⠀⠀⠀⢸⡇⠀⠁⠀⠀⠀⠀⠁⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠁⠀⠀",
)
ARC, FLAT = 0.95, 3.0  # the radius of the horizon, in widths of the canvas; flat in a low window
DOTS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))


def _rgb(colour: str) -> tuple[int, ...]:
    return tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))


def mix(a: str, b: str, t: float) -> str:
    parts = zip(_rgb(a), _rgb(b), strict=True)
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in parts)


def spectrum(t: float, strength: float = 1.0) -> str:
    """The blue to red line at t (0 left, 1 right), white in the middle; dimmer is darker."""
    x = min(1.0, max(0.0, 1 - abs(t - 0.5) / 0.32))
    colour = mix(BLUE if t < 0.5 else RED, MIDDLE, x * x * (3 - 2 * x))
    return mix("#000000", colour, strength)


class Canvas:
    """A block of cells to draw on. Later drawings cover earlier ones."""

    def __init__(self, width: int, height: int):
        self.width, self.height = max(1, width), max(1, height)
        self.cells = [[(" ", "")] * self.width for _ in range(self.height)]
        self.dots = np.zeros((self.height, self.width), dtype=int)

    def dot(self, x: int, y: int, colour: str) -> None:
        """One braille dot; x and y count dots."""
        col, row = x // 2, y // 4
        if 0 <= col < self.width and 0 <= row < self.height:
            self.dots[row, col] |= DOTS[y % 4][x % 2]
            self.cells[row][col] = (chr(0x2800 + int(self.dots[row, col])), colour)

    def write(self, x: int, y: int, text: str, style: str = NORMAL) -> None:
        for i, ch in enumerate(text):
            if 0 <= x + i < self.width and 0 <= y < self.height:
                self.cells[y][x + i] = (ch, style)

    def middle(self, y: int, text: str, style: str = NORMAL) -> None:
        self.write((self.width - len(text)) // 2, y, text, style)

    def paste(self, x: int, y: int, block: list[list[tuple[str, str]]]) -> None:
        for r, row in enumerate(block):
            for c, cell in enumerate(row):
                inside = 0 <= x + c < self.width and 0 <= y + r < self.height
                if inside and cell[0] != " ":
                    self.cells[y + r][x + c] = cell

    def text(self) -> Text:
        out = Text(no_wrap=True, end="")
        for r, row in enumerate(self.cells):
            for ch, style in row:
                out.append(ch, style or None)
            if r < self.height - 1:
                out.append("\n")
        return out


def picture(rows: Sequence[tuple[str, str, str]]) -> list[list[tuple[str, str]]]:
    """The logo or the name from wordmark.py, ready to paste."""

    def style(front: str, behind: str) -> str:
        front, behind = (wordmark.COLOURS.get(c, "") for c in (front, behind))
        return f"{front} on {behind}" if behind else front

    return [[(ch, style(f, b)) for ch, f, b in zip(*row, strict=True)] for row in rows]


def fall(width: int, off: float, bend: float = ARC) -> int:
    """How many rows the lowest arc has come down, `off` columns from its top."""
    radius = bend * width * 2
    return math.ceil((radius - math.sqrt(radius**2 - (off * 2) ** 2)) / 4)


def arcs(c: Canvas, peak: float, shown: float = 1.0, bend: float = ARC) -> None:
    """Four arcs of one horizon across the canvas, the lowest with its top at row `peak`.

    shown: how much of it is lit, from the middle outwards."""
    w = c.width * 2
    radius = bend * w
    room = min(1.0, peak * 4 / (0.082 * w))  # the highest one stays on the canvas
    for lift, strength in ((0.082, 0.24), (0.045, 0.34), (0.018, 0.5), (0.0, 1.0)):
        r = radius + lift * room * w
        for x in range(w):
            off = x - (w - 1) / 2
            if abs(off) > shown * w / 2:
                continue
            y = peak * 4 + radius - math.sqrt(r * r - off * off)
            c.dot(x, round(y), spectrum(x / (w - 1), strength))


def rule(width: int) -> Text:
    out = Text(no_wrap=True, end="")
    for x in range(width):
        out.append("─", spectrum(x / max(1, width - 1)))
    return out


def line(c: Canvas, values: Sequence[float], low: float, high: float,
         colour: str | Sequence[str], broken: bool = False) -> None:  # fmt: skip
    """A line across the whole canvas. colour: one for all, or one for each value. broken: with
    gaps, so that it can be told from another one without its colour."""
    w, h, last = c.width * 2, c.height * 4, None
    for x in range(w):
        i = round(x * (len(values) - 1) / max(1, w - 1))
        y = round((h - 1) * (1 - (values[i] - low) / max(high - low, 1e-9)))
        shade = colour if isinstance(colour, str) else colour[i]
        steps = range(min(y, last), max(y, last) + 1) if last is not None else (y,)
        for step in () if broken and x % 8 > 4 else steps:
            c.dot(x, step, shade)
        last = y


def level(c: Canvas, value: float, low: float, high: float, colour: str) -> int:
    """A dotted line across at one value; gives its row."""
    y = round((c.height * 4 - 1) * (1 - (value - low) / max(high - low, 1e-9)))
    for x in range(0, c.width * 2, 4):
        c.dot(x, y, colour)
    return y // 4


def marks(low: float, high: float, most: int = 4) -> list[float]:
    """Round numbers between low and high for the labels of an axis."""
    step = 10 ** math.floor(math.log10(max(high - low, 1e-9) / most))
    step = next(step * k for k in (1, 2, 5, 10, 20) if (high - low) / (step * k) <= most)
    first = math.ceil(low / step)
    return [k * step for k in range(first, math.floor(high / step) + 1)]
