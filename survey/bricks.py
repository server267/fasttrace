"""Disk-backed 128³ CT chunks, subdivided into contiguous 16³ micro-bricks."""
from contextlib import closing
import ctypes
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import threading

import numpy as np

from .geometry import nodes
from .volume import Volume, parallel_map


def pack(chunk):
    """Transpose the three block axes ahead of the three within-block axes."""
    return chunk.reshape(8, 16, 8, 16, 8, 16).transpose(0, 2, 4, 1, 3, 5).reshape(-1)


def touched(grid, reach=12):
    """Original corner rule, including the low-edge clamp."""
    valid = grid.x >= 0
    points = np.stack([a[valid] for a in reversed(grid.xyz)], -1)
    needed = set()
    for corner in np.ndindex(2, 2, 2):
        chunk = np.floor((points + (np.array(corner) * 2 - 1) * reach) / 128).astype(np.int64)
        ids = np.maximum(chunk, 0) @ np.array([1 << 40, 1 << 20, 1])
        needed.update((int(i >> 40), int(i >> 20 & 0xfffff), int(i & 0xfffff))
                      for i in np.unique(ids))
    return needed


def select_chunks(shape, needed, box=None, mask=None):
    """Match the original asymmetric mask halo and the 12-voxel slab margin."""
    if box is None:
        coords = np.array(sorted(needed))
        low, high = coords.min(0) * 128, coords.max(0) * 128 + 127
    else:
        low, high = np.array(box[::2]), np.array(box[1::2])
    start = np.maximum(0, (low - 12) // 128)
    end = np.minimum((np.array(shape) + 127) // 128, (high + 12) // 128 + 1)
    jobs = []
    for key in product(*(range(a, b) for a, b in zip(start, end))):
        if key not in needed:
            continue
        z, y, x = (i * 8 for i in key)
        if mask is None or mask[z:z+9, max(0, y-1):y+9, max(0, x-1):x+9].any():
            jobs.append(key)
    return start, end, jobs


def fetch(url, folder, needed, workers, box=None, mask=None):
    """Write the completion metadata last so interrupted stores are recognizable."""
    folder.mkdir(exist_ok=True, parents=True)
    with closing(Volume(url, workers)) as volume:
        if volume.width != 128:
            raise ValueError("The flattening kernel requires 128-cubed CT chunks")
        start, end, jobs = select_chunks(volume.shape, needed, box, mask)
        if not jobs:
            raise ValueError("No CT chunks intersect the selected strips")
        data = np.lib.format.open_memmap(folder / "data.npy", "w+", np.uint8,
                                         (len(jobs), 128**3))
        index = np.full(end - start, -1, np.int32)

        def put(job):
            slot, key = job
            chunk = volume.brick(key)
            if chunk is not None:
                data[slot] = pack(chunk)
                index[tuple(key - start)] = slot

        for _ in parallel_map(put, enumerate(jobs), workers):
            pass
        data.flush()
        np.save(folder / "index.npy", index)
        meta = dict(origin=(start * 128).tolist(), count=int((index >= 0).sum()),
                    bytes=volume.bytes)
        (folder / "store.json").write_text(json.dumps(meta))
        print(f"CT chunks {meta['count']} of {len(jobs)}, {volume.bytes / 1e9:.2f} GB", flush=True)


def native_kernel():
    """Bind the C sampler only when the optional library has been built."""
    path = Path(__file__).with_name("libflat.so")
    if not path.is_file():
        return None
    function = ctypes.CDLL(str(path)).flat
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    function.argtypes = [ptr, ptr, integer, integer, integer, ptr, ptr, ptr,
                         integer, integer, integer, integer, ptr, integer]
    function.restype = None
    return function


_fallback_lock = threading.Lock()


@dataclass
class Store:
    data: np.ndarray
    index: np.ndarray
    origin: np.ndarray

    @classmethod
    def open(cls, folder):
        meta = json.loads((folder / "store.json").read_text())
        return cls(np.load(folder / "data.npy", mmap_mode="r"),
                   np.load(folder / "index.npy"), np.array(meta["origin"], np.float32))

    def layers(self, grid, threads, half=8):
        """Offset -8 through +8 along the interpolated unit normal, centre at 8."""
        points, normals, valid = nodes(grid)
        points = np.ascontiguousarray(points - self.origin, np.float32)
        normals = np.ascontiguousarray(normals, np.float32)
        mask = np.ascontiguousarray(valid, np.uint8)
        rows, cols = mask.shape
        step = grid.step
        result = np.zeros((2 * half + 1, rows * step, cols * step), np.uint8)
        kernel = native_kernel()
        if kernel is None:
            from .fallback import flatten
            with _fallback_lock:
                flatten(self.data, self.index, points, normals, valid, step, half, result, threads)
        else:
            kernel(self.data.ctypes.data, self.index.ctypes.data, *self.index.shape,
                   points.ctypes.data, normals.ctypes.data, mask.ctypes.data, rows, cols,
                   step, half, result.ctypes.data, threads)
        return result
