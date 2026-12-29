#!/usr/bin/env python3
"""Sequential CPU comparisons on local m7 predictions. See README.md for the case format."""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np


MODES = ("old", "solver", "crest", "full", "half4", "half6", "half8")


def axis_knots(path):
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        if "control_points" in data:
            data = [[k[d] for d in "zxy"] for k in data["control_points"]]
        else:
            data = data["knots_z_x_y"]
    knots = np.array(sorted(data), dtype=float)
    if (knots.ndim != 2 or knots.shape[1] != 3 or len(knots) < 2
            or not np.isfinite(knots).all() or np.any(np.diff(knots[:, 0]) <= 0)):
        raise ValueError("Axis must contain at least two finite [z,x,y] knots at distinct z")
    return knots


def box_text(box):
    return ",".join(f"{a}:{b}" for a, b in zip(box[::2], box[1::2]))


def prepare(case, work, small=False):
    """Reuse a whole mapped slab, or copy a crop in bounded z strips once per case."""
    path = Path(case["surface"]).resolve(strict=True)
    if path.is_dir():
        import zarr
        src = zarr.open_array(str(path), mode="r")
    else:
        src = np.load(path, mmap_mode="r", allow_pickle=False)
    if src.ndim != 3 or src.dtype != np.uint8:
        raise ValueError("Expected a 3D uint8 m7 prediction in z,y,x order")
    origin = case.get("origin")
    sidecar = Path(str(path) + ".json")
    if origin is None and sidecar.is_file():
        bounds = json.loads(sidecar.read_text())
        if len(bounds) != 6 or not isinstance(bounds, list):
            raise ValueError("Expected six scan bounds in the .npy.json sidecar")
        origin = bounds[::2]
        if tuple(b - a for a, b in zip(origin, bounds[1::2])) != src.shape:
            raise ValueError("Sidecar extent differs from input shape")
    origin = tuple(origin or (0, 0, 0))
    if len(origin) != 3:
        raise ValueError("Expected a z,y,x origin")
    bounds = [v for a, n in zip(origin, src.shape) for v in (a, a + n)]
    box = case.get("box") or bounds
    if len(box) != 6 or not all(isinstance(v, int) and v >= 0 for v in box):
        raise ValueError("Expected six nonnegative integer scan bounds")
    start = [a - lo for a, lo in zip(box[::2], origin)]
    shape = tuple(b - a for a, b in zip(box[::2], box[1::2]))
    if any(a < 0 or n < 2 or a + n > m for a, n, m in zip(start, shape, src.shape)):
        raise ValueError(f"Box {box_text(box)} outside {box_text(bounds)} or too small")
    if small and (math.prod(shape) > 5_000_000 or max(shape) > 512):
        raise ValueError("Use a smaller smoke box (at most 5M voxels, 512 per side)")
    if path.is_dir() or box != bounds or not src.flags.c_contiguous:
        path = work / "surface.npy"
        crop = np.lib.format.open_memmap(path, "w+", np.uint8, shape)
        z, y, x = start
        dz = max(1, (32 << 20) // (shape[1] * shape[2]))
        for i in range(0, shape[0], dz):
            end = min(shape[0], i + dz)
            crop[i:end] = src[z+i:z+end, y:y+shape[1], x:x+shape[2]]
        crop.flush()
        del crop
    axis = work / "axis.json"
    axis.write_text(json.dumps(axis_knots(case["axis"]).tolist()))
    if case["curl"] not in (-1, 1) or not 0 < case["voxel"] < math.inf:
        raise ValueError("Set curl to +1 or -1 and voxel to the scan pitch in micrometres")
    return dict(case, surface=path, axis=axis, box=box)


@contextlib.contextmanager
def cpu_set(n):
    """Let every child thread inherit the same CPU set, including flattening pthreads."""
    if not hasattr(os, "sched_getaffinity"):
        yield None
        return
    allowed = os.sched_getaffinity(0)
    if n > len(allowed):
        raise ValueError(f"Requested {n} CPUs but only {len(allowed)} available")
    selected = sorted(allowed)[:n]
    os.sched_setaffinity(0, selected)
    try:
        yield selected
    finally:
        os.sched_setaffinity(0, allowed)


def execute(cmd, env, timeout):
    with tempfile.TemporaryFile() as log:
        begin = time.monotonic()
        with subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
            try:
                if timeout is None:
                    _, status, usage = os.wait4(proc.pid, 0)
                    proc.returncode = os.waitstatus_to_exitcode(status)
                    cpu = usage.ru_utime + usage.ru_stime
                    rss = usage.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
                else:
                    proc.wait(timeout=timeout)
                    cpu = rss = None
            except BaseException:
                proc.kill()
                proc.wait()
                raise
            wall = time.monotonic() - begin
        log.seek(0)
        text = log.read().decode(errors="replace")
        if proc.returncode:
            print(text[-1800:], file=sys.stderr)
            raise RuntimeError(f"unroll-trace returned {proc.returncode}")
    return text, dict(wall_s=wall, cpu_s=cpu, peak_mib=rss)


def trace(binary, case, mode, threads, out, *, graph=False, timeout=None, extra=(), stride_override=None):
    env = os.environ.copy()
    for key in ("HX_SLOW_CREST", "HX_SLOW_SOLVER", "HX_NO_WARM", "HX_DUMP_TERMS",
                "OMP_PLACES", "OMP_PROC_BIND", "GOMP_CPU_AFFINITY"):
        env.pop(key, None)
    if mode in ("old", "solver"):
        env["HX_SLOW_CREST"] = "1"
    if mode in ("old", "crest"):
        env["HX_SLOW_SOLVER"] = "1"
    env.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE", OMP_MAX_ACTIVE_LEVELS="1")
    half = mode.startswith("half")
    stride = stride_override or (int(mode[4:]) if half else 8)
    jobs = min(threads, 8)
    cmd = [binary, "--surface", case["surface"], "--axis", case["axis"],
           "--box", box_text(case["box"]), "--voxel", str(case["voxel"]),
           "--curl", str(case["curl"]), "--no-device", "--timings", "--out", out,
           "--min-nodes", str(case.get("min_nodes", 48)), "--draw-jobs", str(jobs)]
    if graph:
        cmd.extend(["--save-graph", out])
    if half:
        cmd.append("--half")
    if mode != "half4":  # exercise the default grid
        cmd.extend(["--stride", str(stride)])
    cmd.extend(extra)
    with cpu_set(threads) as cpus:
        log, result = execute(cmd, env, timeout)
    expected = "original" if mode in ("old", "solver") else "fast"
    if f"trace: CPU crest {expected}" not in log:
        raise ValueError(f"Expected {expected} CPU crest. Check the build and available RAM")
    record = json.loads((out / "record.json").read_text())
    pitch = stride * (2 if half else 1)
    for rec in [record, *record["pieces"]]:
        if rec["stride"] != pitch or not math.isclose(rec["voxel_um"], case["voxel"]):
            raise ValueError("Wrong scan pitch or stride")
    for item in record["pieces"]:
        if not np.allclose(item["scale"], [1 / pitch] * 2):
            raise ValueError("Wrong piece scale")
    if not record["surfels"]:
        raise ValueError("No surfels, choose a box inside papyrus")
    energy = re.search(r"exact solve \d+ patches, (\d+) terms .*?energy=(-?\d+)", log)
    timings = {name: float(secs) for name, secs in
               re.findall(r"^trace timing: (\w+) ([\d.]+)", log, re.M) if name != "draw_jobs"}
    if not energy or not {"crest", "draws", "exact_solve"} <= timings.keys():
        raise ValueError("Missing solve or stage timings")
    draws = re.findall(r"^trace: draw (\d+) energy=(\d+)", log, re.M)
    if int(energy[1]) and record["patches"] > 1:
        if [int(d) for d, _ in draws] != list(range(1, 9)):
            raise ValueError("Missing CPU draw energies. Rebuild with patch 0002")
    pieces = record["pieces"]
    result.update(mode=mode, threads=threads, cpus=cpus, draw_jobs=jobs, stage_s=timings,
                  terms=int(energy[1]), energy=int(energy[2]), stride=pitch,
                  draw_energies=[int(e) for _, e in draws],
                  area_ge_1p2_cm2=sum(p["area_mm2"] for p in pieces if p["area_mm2"] >= 120) / 100,
                  **{k: record[k] for k in ("surfels", "patches", "piece_count", "area_cm2",
                                           "largest_cm2", "fold_splits", "isometric_pass")})
    return result


def solver_checks(rows):
    """Compare only runs with the same crest, resolution, repeat and CPU allocation."""
    completed = {}
    for row in rows:
        if "error" not in row:
            key = row["case"], row["threads"], row["repeat"]
            completed.setdefault(key, {})[row["mode"]] = row
    checks = []
    for (name, threads, repeat), modes in completed.items():
        for left, right in (("old", "solver"), ("crest", "full")):
            if left not in modes or right not in modes:
                continue
            a, b = modes[left], modes[right]
            fields = ("surfels", "patches", "terms", "energy", "draw_energies")
            checks.append(dict(case=name, threads=threads, repeat=repeat, pair=[left, right],
                               differences=[f for f in fields if a[f] != b[f]]))
    return checks


class Reference:
    """Optional checked xyz node grid. Follow the pilot's 4x interpolation and jump metric."""

    def __init__(self, path):
        import cv2
        from scipy import ndimage
        from scipy.spatial import cKDTree

        cv2.setNumThreads(1)
        with np.load(path, allow_pickle=False) as data:
            grid = np.stack([data[k] for k in "zyx"], axis=-1).astype(np.float32)
        ok = (grid >= 0).all(-1)
        if not ok.any():
            raise ValueError("Empty checked sheet")
        if not ok.all():
            _, labels = cv2.distanceTransformWithLabels(
                (~ok).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            nearest = np.zeros(labels.max() + 1, np.int64)
            nearest[labels[ok]] = np.flatnonzero(ok)
            grid = grid.reshape(-1, 3)[nearest[labels]]
        h, w = ok.shape
        u, v = np.meshgrid(np.minimum(np.arange(w * 4, dtype=np.float32) / 4, w - 1),
                           np.minimum(np.arange(h * 4, dtype=np.float32) / 4, h - 1))
        points = cv2.remap(grid, u, v, cv2.INTER_LINEAR)
        mask = cv2.remap(ok.astype(np.uint8), u, v, cv2.INTER_NEAREST).astype(bool)
        smooth = cv2.GaussianBlur(points, (0, 0), 12)
        normals = np.cross(np.gradient(smooth, axis=1), np.gradient(smooth, axis=0))
        normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-6)
        self.points = points[mask]
        self.normals = normals[mask]
        self.inner = ndimage.binary_erosion(mask, iterations=6)[mask]
        self.tree = cKDTree(self.points)
        self.step = np.median(self.tree.query(self.points[::97], k=2)[0][:, 1])
        self.lo, self.hi = self.points.min(0) - 40, self.points.max(0) + 40

    def score(self, out, pitch, voxel):
        import tifffile
        from scipy import ndimage

        count = front = weighted = 0
        reach = max(1, round(24 / pitch))
        for folder in sorted(out.glob("piece-*")):
            grid = np.stack([tifffile.imread(folder / f"{k}.tif") for k in "zyx"], axis=-1)
            use = (grid[..., 2] > 0) & ((grid > self.lo) & (grid < self.hi)).all(-1)
            if use.sum() < 30:
                continue
            query = grid[use]
            dist, idx = self.tree.query(query, distance_upper_bound=41)
            near = np.isfinite(dist)
            idx = idx[near]
            delta = query[near] - self.points[idx]
            offset = (delta * self.normals[idx]).sum(1)
            tangent = np.linalg.norm(delta - offset[:, None] * self.normals[idx], axis=1)
            offset[(tangent > self.step * 1.5) | ~self.inner[idx]] = np.nan
            values = np.full(len(query), np.nan, np.float32)
            values[near] = np.abs(offset)
            grid_offset = np.full(use.shape, np.nan, np.float32)
            grid_offset[use] = values
            on = grid_offset < 4
            if on.any():
                count += int(on.sum())
                weighted += float(np.median(grid_offset[on])) * int(on.sum())
                jumps = ndimage.binary_dilation(on, iterations=reach) & (grid_offset >= 7)
                front += int(jumps.sum())
        mm = pitch * voxel * 1e-3
        area = count * mm * mm / 100
        return dict(checked_cm2=area, weighted_piece_median_vox=weighted / count if count else None,
                    jump_mm_per_cm2=front * mm / reach / area if area else None)


def summarize(rows):
    groups = {}
    for row in rows:
        key = row["case"], row["threads"], row["mode"]
        groups.setdefault(key, []).append(row)
    result = []
    for (name, threads, mode), runs in groups.items():
        valid = [r for r in runs if "error" not in r and r["repeat"] >= 0]
        if not valid:
            continue
        def med(key):
            vals = [r[key] for r in valid if r.get(key) is not None]
            return statistics.median(vals) if vals else None
        metrics = ("wall_s", "cpu_s", "peak_mib", "surfels", "area_cm2", "area_ge_1p2_cm2",
                   "largest_cm2", "piece_count", "checked_cm2", "weighted_piece_median_vox",
                   "jump_mm_per_cm2")
        summary = {k: med(k) for k in metrics}
        stages = set.intersection(*(set(r["stage_s"]) for r in valid))
        summary.update(case=name, threads=threads, mode=mode, n=len(valid),
                       stage_s={k: statistics.median(r["stage_s"][k] for r in valid)
                                for k in sorted(stages)},
                       wall_range_s=[min(r["wall_s"] for r in valid), max(r["wall_s"] for r in valid)],
                       energies=sorted({r["energy"] for r in valid}))
        result.append(summary)
    for r in result:
        base = next((b for b in result if b["mode"] == "old" and b["case"] == r["case"]
                     and b["threads"] == r["threads"]), None)
        if base:
            r["speedup_vs_old"] = base["wall_s"] / r["wall_s"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="local JSON list of cases")
    parser.add_argument("--binary", type=Path, default=Path("./unroll-trace"))
    parser.add_argument("--output", type=Path, default=Path("measurements.json"))
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0 or min(args.threads) < 1:
        parser.error("Use positive threads and repeats, nonnegative warmups")
    if len(set(args.threads)) != len(args.threads) or len(set(args.modes)) != len(args.modes):
        parser.error("Give each thread count and mode only once")
    if args.output.exists():
        parser.error("Choose a new --output path")
    binary = args.binary.resolve(strict=True)
    cases = json.loads(args.cases.read_text())
    if not cases or len({c["name"] for c in cases}) != len(cases):
        parser.error("Provide at least one case, with distinct public labels")
    report = dict(base="d1d5c6c", platform=platform.system(), machine=platform.machine(),
                  binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  repeats=args.repeats, warmups=args.warmups, modes=args.modes,
                  threads=args.threads, cases=[], runs=[])

    def save():
        report["medians"] = summarize(report["runs"])
        report["solver_checks"] = solver_checks(report["runs"])
        part = args.output.with_suffix(args.output.suffix + ".part")
        part.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        part.replace(args.output)

    for original in cases:
        with tempfile.TemporaryDirectory() as tmp:
            case = prepare(original, Path(tmp))
            name = case["name"]
            report["cases"].append(dict(name=name, box=case["box"], voxel=case["voxel"],
                                        curl=case["curl"], min_nodes=case.get("min_nodes", 48),
                                        reference=bool(case.get("reference"))))
            sheet = Reference(case["reference"]) if case.get("reference") else None
            for threads in args.threads:
                for rep in range(-args.warmups, args.repeats):
                    order = args.modes if rep % 2 == 0 else args.modes[::-1]
                    for mode in order:
                        print(name, threads, rep, mode, file=sys.stderr, flush=True)
                        row = dict(case=name, threads=threads, repeat=rep, mode=mode)
                        with tempfile.TemporaryDirectory(dir=tmp) as folder:
                            try:
                                row.update(trace(binary, case, mode, threads, Path(folder)))
                                if sheet:
                                    row.update(sheet.score(Path(folder), row["stride"], case["voxel"]))
                            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                                print(exc, file=sys.stderr)
                                row["error"] = type(exc).__name__
                        report["runs"].append(row)
                        save()
    if any("error" in row for row in report["runs"]):
        sys.exit("Some runs failed. See stderr and the JSON error rows.")
    if any(check["differences"] for check in report["solver_checks"]):
        sys.exit("Paired CPU solver results differ. Inspect solver_checks in the JSON.")


if __name__ == "__main__":
    main()
