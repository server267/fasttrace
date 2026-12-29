#!/usr/bin/env python3
"""Compare CPU paths on one small box and independently check --half coordinates."""
import argparse
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.spatial import cKDTree
import tifffile

from measure import prepare, trace


SURFEL = np.dtype([(name, "=f4") for name in
                   "x y z nx ny nz score cos_w sin_w spacing theta".split()] +
                  [(name, "=i4") for name in "cell count patch winding".split()])


def check(condition, message):
    if not condition:
        raise ValueError(message)


def graph(folder, expected):
    with (folder / "surfels.bin").open("rb") as f:
        n, pieces = np.fromfile(f, "=i8", 2)
        check(n == expected and n > 0, "Graph size mismatch")
        surfels = np.fromfile(f, SURFEL, n)
        ids = np.fromfile(f, "=i4", n)
        check(len(ids) == n and not f.read(1), "Truncated or oversized graph")
        return surfels, ids, pieces


def positions(surfels):
    return np.column_stack([surfels[k] for k in "xyz"])


def pooled_control(case, work):
    """Independently pool a crop and apply the inverse center transform to its axis."""
    src = np.load(case["surface"])
    z, y, x = np.array(src.shape) // 2
    data = src[:2*z, :2*y, :2*x].reshape(z, 2, y, 2, x, 2)
    values = (data.sum(axis=(1, 3, 5), dtype=np.uint16) + 4) // 8
    surface, axis = work / "pooled.npy", work / "pooled.json"
    np.save(surface, values.astype(np.uint8))
    lo = np.array(case["box"][::2])
    offset = lo % 2 + 0.5
    knots = np.array(json.loads(case["axis"].read_text()))
    axis.write_text(json.dumps(((knots - offset[[0, 2, 1]]) / 2).tolist()))
    box = np.column_stack((lo // 2, lo // 2 + values.shape)).ravel().tolist()
    return dict(case, surface=surface, box=box, axis=axis, voxel=2 * case["voxel"]), offset[::-1]


def verify_half(folder, control, rows, offset):
    a, ids, count = graph(folder, rows[0]["surfels"])
    b, ref_ids, ref_count = graph(control, rows[1]["surfels"])
    check(count == ref_count and len(a) == len(b), "Half graph counts differ")
    np.testing.assert_array_equal(ids, ref_ids)
    np.testing.assert_allclose(positions(a), 2 * positions(b) + offset, rtol=0, atol=0.005)
    for k in SURFEL.names[3:]:
        np.testing.assert_array_equal(a[k], b[k] * (2 if k == "spacing" else 1))
    scan = json.loads((folder / "record.json").read_text())
    ref = json.loads((control / "record.json").read_text())
    check(scan["piece_count"] == ref["piece_count"] > 0, "Need matching, nonempty pieces")
    check(math.isclose(scan["area_cm2"], ref["area_cm2"]), "Area changed on output")
    for item in scan["pieces"]:
        path, other = folder / item["uuid"], control / item["uuid"]
        meta = json.loads((path / "meta.json").read_text())
        check(meta == item, "Record and piece metadata disagree")
        q = np.load(path / "quality.npy")
        np.testing.assert_array_equal(q, np.load(other / "quality.npy"))
        valid = q != 0
        xyz = []
        for i, key in enumerate("xyzw"):
            u = tifffile.imread(path / f"{key}.tif")
            v = tifffile.imread(other / f"{key}.tif")
            if key == "w":
                np.testing.assert_array_equal(u, v)
                continue
            check(np.all(u[~valid] == -1), "A missing coordinate was transformed")
            np.testing.assert_allclose(u[valid], 2 * v[valid] + offset[i], rtol=0, atol=0.005)
            xyz.append(u[valid])
        np.testing.assert_allclose(meta["bbox"], [np.min(xyz, 1), np.max(xyz, 1)])
        step = meta["stride"] * meta["voxel_um"] * 1e-3
        np.testing.assert_allclose([meta["width_mm"], meta["height_mm"], meta["area_mm2"]],
                                   [q.shape[1] * step, q.shape[0] * step, valid.sum() * step**2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface", help="local uint8 level-0 m7 Zarr array or .npy")
    parser.add_argument("axis", help="matching axis JSON")
    parser.add_argument("--binary", type=Path, default=Path("./unroll-trace"))
    parser.add_argument("--origin", nargs=3, type=int, metavar=("Z", "Y", "X"))
    parser.add_argument("--box", nargs=6, type=int, default=[9985, 10050, 3489, 3682, 4547, 4740],
                        metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    parser.add_argument("--voxel", type=float, default=8.64)
    parser.add_argument("--curl", type=int, choices=[-1, 1], default=1)
    parser.add_argument("--half-stride", type=int, choices=[4, 6, 8], default=6)
    args = parser.parse_args()
    run_checks(args, {}, threads=1, deadline=time.monotonic() + 240)


def run_checks(args, report, *, threads, deadline):
    """Share the single-box checks with the batch recorder, including failed cases."""
    binary = args.binary.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        case = prepare(vars(args), work, small=True)
        pitch = args.half_stride
        half = f"half{pitch}"
        rows = report["runs"] = {}

        def one(label, source, mode, **kwargs):
            rows[label] = trace(binary, source, mode, threads, work / label, graph=True,
                                timeout=max(0.01, deadline - time.monotonic()), **kwargs)
            r = rows[label]
            print(f"{label:9} {r['wall_s']:8.3f} {r['surfels']:9} {r['terms']:8} {r['energy']:9} "
                  f"{r['piece_count']:7} {r['area_cm2']:9.5f} {r['largest_cm2']:9.5f}", flush=True)

        print("mode        wall_s   surfels    terms    energy  pieces  area_cm2   largest")
        for mode in ("old", "solver", "crest", "full", half):
            one(mode, case, mode)
        for left, right in (("old", "solver"), ("crest", "full")):
            a, b = rows[left], rows[right]
            check(a["terms"] == b["terms"] > 0, "No common winding problem")
            check(a["energy"] == b["energy"], "Solver energy mismatch")
            check(a["draw_energies"] == b["draw_energies"] and len(a["draw_energies"]) == 8,
                  "Draw energy mismatch")
        print("Both crest paths passed the exact and all eight draw energy comparisons.")
        old, solver, full = [graph(work / k, rows[k]["surfels"])[0] for k in ("old", "solver", "full")]
        np.testing.assert_array_equal(positions(old), positions(solver))
        delta = solver["winding"].astype(np.int64) - old["winding"]
        values, counts = np.unique(delta, return_counts=True)
        shift = values[counts.argmax()]
        report["winding_shift"] = int(shift)
        report["different_windings"] = int(np.sum(delta != shift))
        print(f"On the original crest, windings differ at {np.sum(delta != shift)}/{len(old)} "
              f"surfels after subtracting the most common shift ({shift}).")
        for label, src, dst in (("old to full", old, full), ("full to old", full, old)):
            distances = cKDTree(positions(dst)).query(positions(src))[0]
            report[label] = dict(matches=int(np.count_nonzero(distances <= .001)),
                                 total=len(distances), limit_voxels=.001)
            print(f"{label}: {100 * np.mean(distances <= 0.001):.2f}% within 0.001 scan voxel")
        control, offset = pooled_control(case, work)
        one("control", control, "full", stride_override=pitch,
            extra=["--bridge", "14", "--stitch", "20", "--consolidate", "42"])
        for key in ("terms", "energy", "draw_energies"):
            check(rows[half][key] == rows["control"][key], f"Half {key} mismatch")
        verify_half(work / half, work / "control", [rows[half], rows["control"]], offset)
        print("Half graph, coordinates, missing cells, winding, scale, bounds and area passed.")


if __name__ == "__main__":
    main()
