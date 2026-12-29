"""Read local or remote cubic uint8 Zarr v2 chunks, always indexed in z,y,x order."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import threading
import time

import numpy as np


def resolve_scan(key, catalogue=None):
    """Match a scroll name or its CT/m7 URL to the other inputs for the scan."""
    data = json.loads(Path(catalogue or Path(__file__).with_name("volumes.json")).read_text())
    for name, row in data.items():
        urls = (row["ct"], row["ct"].rsplit("/", 1)[0], row["m7"], row["m7"] + "/0")
        if key == name or key.rstrip("/") in urls:
            return dict(row, scroll=name)
    raise ValueError("Unknown scroll or URL. Supply its CT and m7 pairing in --catalogue")


def read_axis(path):
    """Accept an axis knot list or the public centre line's control_points JSON."""
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, dict):
        if "control_points" in raw:
            raw = sorted([point[k] for k in "zxy"] for point in raw["control_points"])
        else:
            raw = raw["knots_z_x_y"]
    knots = np.asarray(raw, dtype=float)
    if knots.ndim != 2 or knots.shape[1] != 3 or len(knots) < 2:
        raise ValueError("Need at least two [z,x,y] axis knots")
    if not np.isfinite(knots).all() or np.any(np.diff(knots[:, 0]) <= 0):
        raise ValueError("Check axis values and z order")
    return knots


def parallel_map(function, items, workers):
    """Keep input order even if jobs finish out of order."""
    if workers == 1:
        yield from map(function, items)
    else:
        with ThreadPoolExecutor(workers) as pool:
            yield from pool.map(function, items)


def chunk_keys(low, high, width):
    """Chunks intersecting the half-open volume [low, high)."""
    return product(*(range(int(a // width), int((b - 1) // width + 1))
                     for a, b in zip(low, high)))


def slices(start, end):
    return tuple(slice(int(a), int(b)) for a, b in zip(start, end))


class Volume:
    """Read each requested brick once. The caller assigns disjoint destination cells."""

    def __init__(self, path, workers):
        self.path = str(path).rstrip("/")
        self.session = None
        self.bytes = 0
        self.lock = threading.Lock()
        if self.path.startswith(("http://", "https://")):
            import requests
            self.session = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=workers,
                                                    pool_maxsize=workers, max_retries=4)
            self.session.mount("https://", adapter)
            response = self.session.get(self.path + "/.zarray", timeout=30)
            response.raise_for_status()
            meta = response.json()
        else:
            meta = json.loads((Path(path) / ".zarray").read_text())
        self.shape = tuple(meta["shape"])
        self.width = meta["chunks"][0]
        if (len(self.shape) != 3 or meta["dtype"] != "|u1" or meta.get("filters")
                or meta["chunks"] != [self.width] * 3 or meta.get("order", "C") != "C"):
            raise ValueError("Expected C-order uint8 Zarr v2 with cubic chunks and no filters")
        self.codec = None
        if meta["compressor"]:
            import numcodecs
            self.codec = numcodecs.get_codec(meta["compressor"])
        self.separator = meta.get("dimension_separator", ".")

    def brick(self, index):
        """Sparse air is absent. Preserve the reference treatment of HTTP 403 as air."""
        key = self.separator.join(map(str, index))
        for attempt in range(5):
            try:
                if self.session is None:
                    try:
                        data = (Path(self.path) / key).read_bytes()
                    except FileNotFoundError:
                        return None
                else:
                    response = self.session.get(self.path + "/" + key, timeout=40)
                    if response.status_code in (403, 404):
                        return None
                    response.raise_for_status()
                    data = response.content
                raw = self.codec.decode(data) if self.codec else data
                chunk = np.frombuffer(raw, np.uint8).reshape((self.width,) * 3)
                with self.lock:
                    self.bytes += len(data)
                return chunk
            except Exception:
                if attempt == 4 or self.session is None:
                    raise
                time.sleep(1.5 * (attempt + 1))

    def crop(self, low, high, workers, points=None):
        """Zero pad outside the volume. Optional points request their eight neighbours."""
        low, high = np.asarray(low, int), np.asarray(high, int)
        out = np.zeros(high - low, np.uint8)
        start, end = np.maximum(low, 0), np.minimum(high, self.shape)
        if np.any(end <= start):
            return out
        if points is None:
            keys = chunk_keys(start, end, self.width)
        else:
            base = np.floor(points).astype(np.int64)
            keys = set()
            for corner in np.ndindex(2, 2, 2):
                block = (base + corner) // self.width
                valid = ((block >= 0) & (block <= np.asarray(self.shape) // self.width)).all(1)
                keys.update(map(tuple, np.unique(block[valid], axis=0)))

        def copy(key):
            chunk = self.brick(key)
            if chunk is not None:
                origin = np.array(key) * self.width
                a, b = np.maximum(origin, start), np.minimum(origin + self.width, end)
                if (b > a).all():
                    out[slices(a - low, b - low)] = chunk[slices(a - origin, b - origin)]

        for _ in parallel_map(copy, keys, workers):
            pass
        return out

    def close(self):
        if self.session:
            self.session.close()
