"""Geometry-only strip selection and two-face comparison with a public sheet."""
import argparse
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import bricks
from .geometry import Grid, inward, sheets
from .reader import prepare_model, Reader
from .scan import save_map
from .section import companion_views, panel, papyrus, write_image
from .volume import resolve_scan, read_axis


def positions(arrays, size=None):
    """Match the original OpenCV pixel centres and strict four-corner mask."""
    valid = arrays["x"] > 0
    if size is None:
        size = (valid.shape[1] * 4, valid.shape[0] * 4)

    def resize(image):
        return cv2.resize(image.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)

    coords = [resize(np.where(valid, arrays[name], 0)) for name in "zyx"]
    return np.stack(coords, -1), resize(valid) > .999


def nearest_strips(sheet, folder, um, threads, limit=4):
    """Select the most overlapping grids using positions alone, before reading ink."""
    points, valid = positions(sheet)
    tree = cKDTree(points[valid])
    scores = []
    for _, path in sheets(folder):
        grid = Grid.load(path)
        coords = np.stack([grid.z, grid.y, grid.x], -1)
        distances, _ = tree.query(coords[grid.valid], distance_upper_bound=3., workers=threads)
        hit = np.isfinite(distances)
        overlap = int(hit.sum()) * (grid.step * um * 1e-4) ** 2
        scores.append((overlap, path))
    return [(area, path) for area, path in sorted(scores, reverse=True)[:limit] if area > .15]


def read_selected(args, scan, grids):
    """Read selected upright strips or both faces of an already prepared public grid."""
    if not grids:
        raise ValueError("No strips passed the overlap threshold")
    knots = read_axis(args.axis) if args.axis else None
    um = scan["um"]
    reader = Reader(prepare_model(args.model, args.villa), args.threads)
    needed = set()
    for grid, _ in grids:
        needed.update(bricks.touched(grid))
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        bricks.fetch(scan["ct"], Path(tmp), needed, args.ct_workers)
        store = bricks.Store.open(Path(tmp))
        for grid, path in grids:
            share = inward(grid, knots)[0]
            orders = "fr" if args.action == "public" else ("f" if share > .5 else "r")
            area = float(grid.valid.sum() * (grid.step * um * 1e-4) ** 2)
            layers = store.layers(grid, args.threads)
            save_map(path, grid, layers, reader, orders, area, share, um)
            del layers


def contrast(image):
    return np.clip((image.astype(np.float32) / 255 - .34) / .36, 0, 1)


def slab_mask(public, valid, slab):
    """Use all six box bounds when available, otherwise the known z interval."""
    if len(slab) not in (2, 6):
        raise ValueError("Expected two z bounds or six z,y,x bounds")
    inside = valid.copy()
    for axis, (lo, hi) in enumerate(zip(slab[::2], slab[1::2])):
        inside &= (public[..., axis] >= lo) & (public[..., axis] < hi)
    return inside


def run_box(maps, z0):
    box = maps.parent / "box.json"
    if not box.is_file():
        return (z0, z0 + 768)
    bounds = json.loads(box.read_text())
    if len(bounds) != 6 or bounds[0] != z0 or not z0 < bounds[1] <= z0 + 768:
        raise ValueError("Run box does not match the requested slab")
    return bounds


def coverage(public, valid, mask, slab, pixel_area):
    """Count public pixels by interpolated scan z, including all unmatched papyrus."""
    inside = slab_mask(public, valid, slab)
    total, hits = int(inside.sum()), int((inside & mask).sum())
    if not total:
        raise ValueError("No valid published pixels inside the requested slab")
    return dict(bounds=list(slab), z_start=slab[0], z_stop_exclusive=slab[1], public_pixels=total,
                public_area_cm2=total * pixel_area, matched_pixels=hits,
                matched_area_cm2=hits * pixel_area, matched_share=hits / total)


def compare(sheet, paths, output, threads, tolerance=3.0, *, um, slab, scan=None, context=False,
            segment=None):
    """Keep the original all-match statistics separate from coverage inside the slab."""
    centre = sheet["c"]
    public, valid = positions(sheet, centre.shape[::-1])
    valid &= centre > 0
    points, values, surfaces, ids, orders = [], [], [], [], []
    paths = sorted(paths)
    for index, path in enumerate(paths):
        with np.load(path) as strip:
            face = "f" if "f" in strip else "r"
            ink = strip[face]
            grid, keep = positions(strip, ink.shape[::-1])
            surface = strip["c"]
            keep &= surface > 0
            points.append(grid[keep])
            values.append(ink[keep])
            surfaces.append(surface[keep])
            ids.append(np.full(int(keep.sum()), index, np.int32))
            orders.append(face)
    if not any(len(v) for v in values):
        raise ValueError("No usable strip maps")

    # Sorted files and the original query order preserve nearest-neighbour ties.
    tree = cKDTree(np.concatenate(points))
    del points
    distance, nearest = tree.query(public[valid], distance_upper_bound=tolerance, workers=threads)
    matched = np.isfinite(distance)
    pixels = int(matched.sum())
    if pixels < 2:
        raise ValueError("No usable overlap with the published sheet")
    mask = np.zeros_like(valid)
    mask[valid] = matched
    indices = nearest[matched]
    scores = np.zeros(valid.shape, np.uint8)
    scores[mask] = np.concatenate(values)[indices]
    surface = np.zeros_like(scores)
    surface[mask] = np.concatenate(surfaces)[indices]
    counts = np.bincount(np.concatenate(ids)[indices], minlength=len(paths))
    del tree, nearest, ids, surfaces, values

    pixel_area = (4 * um * 1e-4)**2
    in_slab = coverage(public, valid, mask, slab, pixel_area)
    files = [dict(file=path.name, face=order, matched_pixels=int(n))
             for path, order, n in zip(paths, orders, counts)]
    report = dict(voxel_um=um, voxels_per_pixel=4, in_slab=in_slab,
                  pixels=pixels, area_cm2=pixels * pixel_area,
                  strips=int(np.count_nonzero(counts)), strip_files=files,
                  limit_voxels=tolerance,
                  median_label=f"Median distance of matched pixels, limit {tolerance:g} voxels",
                  median_voxels=float(np.median(distance[matched])),
                  statistics_scope="All matched pixels, including any beyond the slab boundary",
                  strip_ink_share=float(np.mean(scores[mask] > 135)))
    if scan is not None:
        report.update(scroll=scan["scroll"], scan=scan["scan"])
    if segment is not None:
        report["segment"] = segment
    scaled = contrast(scores)
    for face in "fr":
        ink = sheet[face]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.corrcoef(contrast(ink)[mask], scaled[mask])[0, 1]
        report[face] = dict(correlation=float(r) if np.isfinite(r) else None,
                            share=float(np.mean(ink[mask] > 135)))
    defined = [f for f in "fr" if report[f]["correlation"] is not None]
    if not defined:
        raise ValueError("Both ink correlations are undefined")
    face = max(defined, key=lambda key: report[key]["correlation"])
    other = "r" if face == "f" else "f"
    report.update(displayed=face, correlation=report[face]["correlation"],
                  public_ink_share=report[face]["share"],
                  other_face_correlation=report[other]["correlation"])

    ys, xs = np.nonzero(mask)
    box = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
    limits = np.percentile(np.concatenate((centre[mask], surface[mask])), [1, 99])
    report["ct_display_limits"] = limits.tolist()
    displayed = (contrast(sheet[face]) * 255).astype(np.uint8)
    rows = [panel(papyrus(centre[box], limits), "1   Published sheet   /   flattened CT"),
            panel(papyrus(surface[box], limits) * mask[box], "2   FastTrace strips   /   flattened CT"),
            panel(displayed[box] * mask[box], "3   Reader V3   /   published sheet"),
            panel((scaled[box] * 255).astype(np.uint8), "4   Reader V3   /   FastTrace strips")]
    write_image(output, np.vstack(rows))
    # Preserve the NPZ-only result even if the optional CT mirror is unavailable.
    sidecar = output.with_suffix(".json")
    sidecar.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if context:
        report["context"] = companion_views(output, scan, sheet, paths, counts, public[mask], limits)
        sidecar.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="action", required=True)
    for name in ("near", "public"):
        task = tasks.add_parser(name)
        task.add_argument("scroll")
        task.add_argument("sheet", type=Path, help="known NPZ for near, tifxyz folder for public")
        task.add_argument("out", type=Path, help="survey directory for near, output NPZ for public")
        task.add_argument("--axis", required=True, type=Path)
        task.add_argument("--threads", type=int, default=10)
        task.add_argument("--ct-workers", type=int, default=64)
        task.add_argument("--catalogue", type=Path)
        task.add_argument("--model", type=Path, default=Path("models/reader-v3.pth"))
        task.add_argument("--villa", type=Path)
        task.add_argument("--scratch", type=Path)
        if name == "near":
            task.add_argument("--limit", type=int, default=4)
    task = tasks.add_parser("compare")
    task.add_argument("sheet", type=Path)
    task.add_argument("maps", type=Path)
    task.add_argument("image", type=Path)
    task.add_argument("--scroll", help="scroll name for maps without run settings")
    task.add_argument("--catalogue", type=Path)
    task.add_argument("--threads", type=int, default=4)
    task.add_argument("--z0", type=int, help="first full-resolution plane of a 768-plane run")
    task.add_argument("--context", action="store_true",
                      help="also render a whole strip and an XY comparison using the scan CT")
    task.add_argument("--tolerance", type=float, default=3.)
    args = parser.parse_args()
    if args.action == "compare":
        settings = args.maps.parent / "settings.json"
        metadata = json.loads(settings.read_text()) if settings.is_file() else {}
        bounds = args.maps.parent / "box.json"
        if "z0" not in metadata and bounds.is_file():
            metadata["z0"] = json.loads(bounds.read_text())[0]
        scroll = args.scroll or metadata.get("scroll")
        z0 = args.z0 if args.z0 is not None else metadata.get("z0")
        if scroll is None or z0 is None:
            task.error("Supply --scroll and --z0 for maps without run settings")
        if z0 < 0 or not np.isfinite(args.tolerance) or args.tolerance <= 0:
            task.error("Use a nonnegative start and a positive, finite distance limit")
        scan = resolve_scan(scroll, args.catalogue)
        with np.load(args.sheet) as sheet:
            result = compare(sheet, args.maps.glob("*.npz"), args.image, args.threads,
                             args.tolerance, um=scan["um"], slab=run_box(args.maps, z0),
                             scan=scan, context=args.context)
        print(json.dumps(result, indent=2))
        return
    scan = resolve_scan(args.scroll, args.catalogue)
    if args.action == "public":
        grids = [(Grid.load(args.sheet, default_step=20), args.out)]
    else:
        with np.load(args.sheet) as sheet:
            chosen = nearest_strips(sheet, args.out, scan["um"], args.threads, args.limit)
        folder = args.out / "v3near"
        folder.mkdir(exist_ok=True)
        if any(folder.glob("*.npz")):
            raise ValueError("Use an empty v3near directory to avoid mixing comparisons")
        grids = [(Grid.load(path), folder / (path.name + ".npz")) for _, path in chosen]
    read_selected(args, scan, grids)


if __name__ == "__main__":
    main()
