"""Free satellite pictures: Sentinel-2, 10 m per pixel, a pass every few days, worldwide.

The pictures are open files (COGs) in a public bucket, one folder per 100 km square and day. This
module finds the square of a place, reads only the tiles of a file that cover it and turns them
into a picture or into plain measures. A car is half a pixel: use it for fields, reservoirs,
mines, building sites, storage yards and whole parking lots, never for counting cars.

Contains modified Copernicus Sentinel data.
"""

from __future__ import annotations

import io
import math
import re
import struct
import zlib
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import numpy as np
from PIL import Image

from agent.public_data import PICTURES as BUCKET
from agent.public_data import DataError, PublicData

# ESA added 1000 to every pixel value from 25 January 2022 and the archive corrected for it only
# weeks later: until then every place looks 0.1 brighter than it was
BAD_FROM, BAD_TO = date(2022, 1, 25), date(2022, 2, 28)
FIRST_DAY = date(2019, 1, 1)  # the archive is worldwide from December 2018
LISTED = re.compile(r"<Key>([^<]+/(S2[A-D]_[0-9A-Z]+_(\d{8})_\d_L2A)/SCL\.tif)</Key>"
                    r"<LastModified>([^<]+)</LastModified>")  # fmt: skip
CLEAR = (4, 5, 6, 7, 11)  # scene classes: vegetation, bare or built, water, unclassified, snow
MEASURES = {
    "brightness": "average red reflectance: concrete, cleared ground, salt, snow and full lots",
    "greenness": "average NDVI: crops and other plants",
    "water": "share of the area that is water: reservoirs and flooding",
    "bare": "share of the area that is bare ground or built up: mines and building sites",
}
MIN_CLEAR = 0.8
WRITTEN_LATE = timedelta(days=5)


@dataclass(frozen=True)
class Place:
    lat: float
    lon: float
    size_km: float = 2.0

    def __post_init__(self) -> None:
        ok = all(isinstance(x, int | float) and math.isfinite(x)
                 for x in (self.lat, self.lon, self.size_km))  # fmt: skip
        if not ok or not (-80 <= self.lat <= 84 and -180 <= self.lon < 180):
            raise DataError("a place needs lat between -80 and 84 and lon between -180 and 180")
        if not 0.2 <= self.size_km <= 10:
            raise DataError("size_km must be between 0.2 and 10")


@dataclass(frozen=True)
class Scene:
    folder: str
    day: date
    known_at: datetime


def utm(lat: float, lon: float) -> tuple[int, float, float]:
    """(zone, easting, northing) in metres on WGS84; northing counts from the equator."""
    zone = int((lon + 180) // 6) + 1
    if 56 <= lat < 64 and 3 <= lon < 12:
        zone = 32
    elif lat >= 72 and 0 <= lon < 42:
        zone = 31 + 2 * int((lon + 3) // 12)
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    n = f / (2 - f)
    phi, dlon = math.radians(lat), math.radians(lon - (zone * 6 - 183))
    e = 2 * math.sqrt(n) / (1 + n)
    t = math.sinh(math.atanh(math.sin(phi)) - e * math.atanh(e * math.sin(phi)))
    xi = math.atan2(t, math.cos(dlon))
    eta = math.asinh(math.sin(dlon) / math.hypot(t, math.cos(dlon)))
    alpha = (n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16, 13 * n**2 / 48 - 3 * n**3 / 5, 61 * n**3 / 240)
    radius = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    east = eta + sum(c * math.cos(2 * j * xi) * math.sinh(2 * j * eta)
                     for j, c in enumerate(alpha, 1))  # fmt: skip
    north = xi + sum(c * math.sin(2 * j * xi) * math.cosh(2 * j * eta)
                     for j, c in enumerate(alpha, 1))  # fmt: skip
    return zone, 500_000 + k0 * radius * east, k0 * radius * north


def square(place: Place) -> tuple[str, float, float]:
    """(bucket path of the 100 km square, easting, northing as used inside its files)"""
    zone, east, north = utm(place.lat, place.lon)
    if north < 0:
        north += 10_000_000
    band = "CDEFGHJKLMNPQRSTUVWX"[min(19, int((place.lat + 80) // 8))]
    column = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")[(zone - 1) % 3][int(east // 100_000) - 1]
    row = "ABCDEFGHJKLMNPQRSTUV"[(int(north // 100_000) + (5 if zone % 2 == 0 else 0)) % 20]
    return f"sentinel-s2-l2a-cogs/{zone}/{band}/{column}{row}", east, north


def scenes(data: PublicData, place: Place, year: int, month: int) -> list[Scene]:
    """The passes of one month, oldest first, one per day.

    known_at is when the file was written, or three days after the pass where the archive was
    filled or rewritten later (pictures are normally out within a day)."""
    path, _, _ = square(place)
    query = {"list-type": "2", "max-keys": "1000", "prefix": f"{path}/{year}/{month}/"}
    page = data.open_bytes(BUCKET, "", "satellite archive", query).decode("utf-8", "replace")
    by_day: dict[date, Scene] = {}
    for key, _, day_text, written in LISTED.findall(page):
        day = datetime.strptime(day_text, "%Y%m%d").date()
        noon = datetime.combine(day, time(12), UTC)
        at = datetime.fromisoformat(written)
        known = at if timedelta(0) <= at - noon <= WRITTEN_LATE else noon + timedelta(days=3)
        if BAD_FROM <= day <= BAD_TO:
            continue
        by_day.setdefault(day, Scene(key.rsplit("/", 1)[0], day, known))
    return [by_day[d] for d in sorted(by_day)]


class Cog:
    """One cloud-optimised GeoTIFF: reads its header once, then only the tiles it is asked for."""

    TYPES = {2: "s", 3: "H", 4: "I", 5: "II", 12: "d"}

    def __init__(self, data: PublicData, path: str):
        self._read = lambda first, length: data.open_bytes(
            BUCKET, path, "satellite picture", part=(first, length))  # fmt: skip
        self._head = self._read(0, 32_768)
        try:
            if self._head[:4] != b"II*\0":
                raise ValueError("not a little-endian TIFF")
            self.levels, at = [], struct.unpack_from("<I", self._head, 4)[0]
            while at:
                if len(self.levels) == 32:  # each half the size of the last: a file has about 5
                    raise ValueError("levels without an end")
                tags, at = self._directory(at)
                self.levels.append(tags)
            top = self.levels[0]
            self.pixel_m = top[33550][0]
            self.west, self.north = top[33922][3], top[33922][4]
            if any(t[259] != (8,) or t[317] != (2,) for t in self.levels):
                raise ValueError("unexpected compression")
        except (struct.error, KeyError, ValueError, IndexError):
            raise DataError("satellite picture: not in the documented layout") from None

    def _directory(self, at: int) -> tuple[dict[int, tuple], int]:
        count, tags = struct.unpack_from("<H", self._head, at)[0], {}
        for i in range(count):
            tag, kind, n, _ = struct.unpack_from("<HHII", self._head, at + 2 + 12 * i)
            if kind not in self.TYPES or kind == 2:
                continue
            form = f"<{n * len(self.TYPES[kind])}{self.TYPES[kind][0]}"
            where = at + 10 + 12 * i
            if struct.calcsize(form) > 4:
                where = struct.unpack_from("<I", self._head, where)[0]
            tags[tag] = struct.unpack_from(form, self._head, where)
        return tags, struct.unpack_from("<I", self._head, at + 2 + 12 * count)[0]

    def window(self, east: float, north: float, size_m: float, pixel_m: float) -> np.ndarray:
        """Rows x columns x bands around a point, from the level nearest to pixel_m."""
        width = self.levels[0][256][0]
        t = min(self.levels, key=lambda v: abs(self.pixel_m * width / v[256][0] - pixel_m))
        step = self.pixel_m * width / t[256][0]
        side, w, h = max(1, round(size_m / step)), t[256][0], t[257][0]
        x0 = int((east - size_m / 2 - self.west) // step)
        y0 = int((self.north - north - size_m / 2) // step)
        x0, x1 = max(0, x0), min(w, x0 + side)
        y0, y1 = max(0, y0), min(h, y0 + side)
        if x1 <= x0 or y1 <= y0:
            raise DataError("satellite picture: the place is outside this file")
        tw, th, bands = t[322][0], t[323][0], t.get(277, (1,))[0]
        kind = np.dtype("<u2" if t[258][0] == 16 else "u1")
        out = np.zeros((y1 - y0, x1 - x0, bands), dtype=kind)
        across = -(-w // tw)
        for ty in range(y0 // th, (y1 - 1) // th + 1):
            for tx in range(x0 // tw, (x1 - 1) // tw + 1):
                n = ty * across + tx
                if not t[325][n]:
                    continue  # an empty tile: no data there
                tile = self._tile(t[324][n], t[325][n], (th, tw, bands), kind)
                a, b = max(y0, ty * th), min(y1, (ty + 1) * th)
                c, d = max(x0, tx * tw), min(x1, (tx + 1) * tw)
                out[a - y0 : b - y0, c - x0 : d - x0] = (
                    tile[a - ty * th : b - ty * th, c - tx * tw : d - tx * tw])  # fmt: skip
        return out

    def _tile(self, first: int, length: int, shape: tuple, kind: np.dtype) -> np.ndarray:
        size = int(np.prod(shape)) * kind.itemsize
        try:
            raw = zlib.decompressobj().decompress(self._read(first, length), size)
            tile = np.frombuffer(raw, dtype=kind).reshape(shape)
        except (zlib.error, ValueError):
            raise DataError("satellite picture: a damaged tile") from None
        return np.cumsum(tile, axis=1, dtype=kind)  # stored as differences along each row


def _classes(data: PublicData, scene: Scene, place: Place) -> np.ndarray:
    _, east, north = square(place)
    file = Cog(data, f"{scene.folder}/SCL.tif")
    return file.window(east, north, place.size_km * 1000, 20)[..., 0]


def clear_share(classes: np.ndarray) -> float:
    return float(np.isin(classes, CLEAR).mean())


def measure(data: PublicData, scene: Scene, place: Place) -> dict | None:
    """Every measure of one pass, over its clear pixels; None when clouds hide the place."""
    _, east, north = square(place)
    kinds = _classes(data, scene, place)
    if clear_share(kinds) < MIN_CLEAR:
        return None
    red, nir = (Cog(data, f"{scene.folder}/{band}.tif")
                .window(east, north, place.size_km * 1000, 20)[..., 0].astype(float)
                for band in ("B04", "B08"))  # fmt: skip
    rows, cols = min(red.shape[0], kinds.shape[0]), min(red.shape[1], kinds.shape[1])
    red, nir, kinds = red[:rows, :cols], nir[:rows, :cols], kinds[:rows, :cols]
    good = np.isin(kinds, CLEAR) & (red + nir > 0)
    if not good.any():
        return None
    red, nir, kinds = red[good], nir[good], kinds[good]
    return dict(brightness=float(red.mean() / 10_000),
                greenness=float(((nir - red) / (nir + red)).mean()),
                water=float((kinds == 6).mean()), bare=float((kinds == 5).mean()))  # fmt: skip


def picture(data: PublicData, place: Place, on_or_before: date) -> tuple[bytes, Scene, float]:
    """(PNG, the pass, clear share) of the newest clear pass, looking back about two months."""
    _, east, north = square(place)
    year, month = on_or_before.year, on_or_before.month
    for _ in range(3):
        for scene in reversed(scenes(data, place, year, month)):
            if scene.day > on_or_before:
                continue
            clear = clear_share(_classes(data, scene, place))
            if clear >= MIN_CLEAR:
                rgb = Cog(data, f"{scene.folder}/TCI.tif").window(
                    east, north, place.size_km * 1000, 10)  # fmt: skip
                zoom = max(1, 900 // max(rgb.shape[:2]))
                img = Image.fromarray(rgb)
                img = img.resize((img.width * zoom, img.height * zoom), Image.Resampling.BICUBIC)
                out = io.BytesIO()
                img.save(out, "PNG")
                return out.getvalue(), scene, clear
        year, month = (year - 1, 12) if month == 1 else (year, month - 1)
    raise DataError("no clear satellite picture of that place in the two months before that day")
