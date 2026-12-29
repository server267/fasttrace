"""Prepare the masked half slab externally, run the CPU tracer and restore piece coordinates."""
from contextlib import closing
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import tifffile

from .volume import Volume, chunk_keys, parallel_map, slices


def scroll_mask(scan, checkout, workers, cached=None):
    """Use the original 1/16 papyrus mask, or compute it with HerculeX's plan.py."""
    if cached:
        return np.load(cached, allow_pickle=False)
    plan_dir = (Path(checkout) / "unroll").resolve()
    if not (plan_dir / "plan.py").is_file():
        raise FileNotFoundError("Set --herculex to the checkout or supply --mask")
    sys.path.insert(0, str(plan_dir))
    try:
        plan = importlib.import_module("plan")
    finally:
        sys.path.pop(0)
    url = scan.get("mask_ct") or scan["ct"].rsplit("/", 1)[0] + "/4"
    with closing(Volume(url, workers)) as volume:
        ct = volume.crop((0, 0, 0), volume.shape, workers)
    factor = int(scan.get("mask_pool", 1))
    if factor > 1:
        shape = np.array(ct.shape) // factor
        ct = ct[slices((0, 0, 0), shape * factor)]
        view = tuple(v for n in shape for v in (n, factor))
        ct = ct.reshape(view).max((1, 3, 5))
    return plan.ct_scroll_mask(ct)


def pool(chunk, mask, indices):
    """Zero masked voxels, round the sum divided by eight. Do not renormalize at edges."""
    size = np.array(chunk.shape) // 2
    data = chunk[slices((0, 0, 0), size * 2)]
    valid = mask[np.ix_(*(a[:2*n] for a, n in zip(indices, size)))]
    shape = tuple(v for n in size for v in (n, 2))
    sums = np.where(valid, data, 0).reshape(shape).sum(axis=(1, 3, 5), dtype=np.uint16)
    return ((sums + 4) // 8).astype(np.uint8)


def half_slab(volume, mask, z0, z1, output, workers):
    """Crop to papyrus plus 32 voxels and pool each even-width source chunk separately."""
    width = volume.width
    if width % 2:
        raise ValueError("Pooling needs an even chunk width")
    band = mask[z0 // 16:(z1 + 15) // 16]
    rows = np.flatnonzero(band.any((0, 2)))
    cols = np.flatnonzero(band.any((0, 1)))
    if not len(rows) or not len(cols):
        raise ValueError("No mask coverage in this slab")
    low = np.maximum(0, [z0, rows[0] * 16 - 32, cols[0] * 16 - 32])
    high = np.minimum(volume.shape, [z1, rows[-1] * 16 + 48, cols[-1] * 16 + 48]) // 2 * 2
    if (high - low < 2).any():
        raise ValueError("Slab outside the prediction")
    out = np.lib.format.open_memmap(output, "w+", np.uint8, tuple(map(int, (high - low) // 2)))

    def occupied(key):
        start = np.array(key) * width
        end = start + width
        start[0], end[0] = max(start[0], z0), min(end[0], high[0])
        return mask[slices(start // 16, end // 16 + 1)].any()

    def process(key):
        brick = volume.brick(key)
        if brick is None:
            return
        origin = np.array(key) * width
        a, b = np.maximum(low, origin), np.minimum(high, origin + width)
        coords = [np.minimum(np.arange(i, j) // 16, n - 1)
                  for i, j, n in zip(a, b, mask.shape)]
        pooled = pool(brick[slices(a - origin, b - origin)], mask, coords)
        start = a // 2 - low // 2
        out[slices(start, start + pooled.shape)] = pooled

    jobs = filter(occupied, chunk_keys(low, high, width))
    for _ in parallel_map(process, jobs, workers):
        pass
    out.flush()
    return np.column_stack((low // 2, high // 2)).ravel().tolist()


def command(binary, scan, surface, axis, box, pieces, stride, minimum, curl):
    """Use the external half-volume convention of the slab runs. Never pool it twice."""
    bounds = ",".join(f"{a}:{b}" for a, b in zip(box[::2], box[1::2]))
    threshold = int(.9 * minimum / (2 * stride * scan["um"] * 1e-4) ** 2)
    return [str(Path(binary).resolve()), "--surface", str(surface), "--axis", str(axis),
            "--box", bounds, "--curl", str(curl), "--stride", str(stride),
            "--voxel", str(2 * scan["um"]), "--bridge", "14", "--stitch", "20",
            "--consolidate", "42", "--sample", scan["scroll"], "--scan", scan["scan"],
            "--timings", "--out", str(pieces), "--min-nodes", str(threshold)]


def restore(piece, stride):
    """Restore positive xyz samples and scale, leaving other tracer metadata as written."""
    if (piece / "full").exists():
        return
    for axis in "xyz":
        path = piece / f"{axis}.tif"
        values = tifffile.imread(path).astype(np.float32)
        positive = values > 0
        values[positive] = values[positive] * 2 + .5
        temporary = path.with_suffix(".tif.tmp")
        tifffile.imwrite(temporary, values, compression="zlib")
        temporary.replace(path)
    path = piece / "meta.json"
    meta = json.loads(path.read_text())
    meta["scale"] = [1 / (2 * stride)] * 2
    path.write_text(json.dumps(meta))
    (piece / "full").write_text("coordinates are full-resolution voxels")


def trace_slab(options, scan, knots, mask, z0, out, scratch):
    """Keep the original axis division, flags and thread settings for parity."""
    pieces = out / "pieces"
    pieces.mkdir()
    surface = scratch / "half.npy"
    with closing(Volume(scan["m7"] + "/0", 32)) as prediction:
        box = half_slab(prediction, mask, z0, z0 + 768, surface, options.io_workers)
        print(f"Fetched {prediction.bytes / 1e6:.1f} MB of m7 chunks", flush=True)
    (out / "box.json").write_text(json.dumps([2 * v for v in box]))
    axis = pieces / "axis_half.json"
    axis.write_text(json.dumps({"knots_z_x_y": (knots / 2).tolist()}))
    cmd = command(options.tracer, scan, surface, axis, box, pieces, options.stride,
                  options.minimum, options.curl or scan["curl"])
    env = dict(os.environ, OMP_NUM_THREADS=str(options.threads), OMP_WAIT_POLICY="PASSIVE")
    with (pieces / "trace.log").open("w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    for _ in parallel_map(lambda p: restore(p, options.stride),
                          sorted(pieces.glob("piece-*")), min(8, options.io_workers)):
        pass
    (out / "traced").write_text("ok")
