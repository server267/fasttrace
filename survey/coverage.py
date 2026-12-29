"""Measure in-box geometric coverage independently of the presence of CT in strip maps."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
import tifffile

from .examples import EXAMPLES, inputs
from .sheet import positions, run_box, slab_mask
from .volume import resolve_scan


def distances(query, folders, selected):
    """One tree per strip bounds memory. Only query the expanded bounding box."""
    any_strip = np.full(len(query), np.inf)
    chosen = any_strip.copy()
    for folder in folders:
        arrays = {key: tifffile.imread(folder / (key + ".tif")) for key in "xyz"}
        points, valid = positions(arrays)
        points = points[valid]
        if not len(points):
            continue
        lo, hi = points.min(0) - 6, points.max(0) + 6
        near = np.ones(len(query), bool)
        for axis in range(3):
            near &= (query[:, axis] >= lo[axis]) & (query[:, axis] <= hi[axis])
        if not near.any():
            continue
        d, _ = cKDTree(points).query(query[near], distance_upper_bound=6, workers=4)
        any_strip[near] = np.minimum(any_strip[near], d)
        if folder.name in selected:
            chosen[near] = np.minimum(chosen[near], d)
    return {"any_strip": any_strip, "compared_strips": chosen}


def measure(public, paths, name, scan, z0):
    root = paths[0].parent.parent
    bounds = run_box(paths[0].parent, z0)
    if len(bounds) != 6:
        raise ValueError("Geometry check requires the full survey box.json")
    with np.load(public) as sheet:
        centre = sheet["c"]
        points, valid = positions(sheet, centre.shape[::-1])
        valid &= centre > 0
    query = points[slab_mask(points, valid, bounds)]
    if not len(query):
        raise ValueError("No published pixels inside the survey box")
    folders = sorted((root / "strips").glob("strip-*"))
    selected = {p.stem for p in paths}
    if not selected.issubset(p.name for p in folders):
        raise ValueError("Missing selected strip grids")
    area = (4 * scan["um"] * 1e-4)**2
    result = dict(scroll=name, slab_z=bounds[:2], voxel_um=scan["um"],
                  sheet_cm2=round(float(valid.sum() * area), 2),
                  sheet_in_slab_cm2=round(len(query) * area, 2),
                  strips=len(folders), strips_compared=len(selected))
    for group, distance in distances(query, folders, selected).items():
        for limit in (3, 6):
            hit = distance < limit
            result[f"{group}_within_{limit}_cm2"] = round(float(hit.sum() * area), 2)
            result[f"{group}_within_{limit}_share"] = round(float(hit.mean()), 3)
            if limit == 3:
                median = round(float(np.median(distance[hit])), 2) if hit.any() else None
                result[f"{group}_median_distance_of_matched"] = median
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    results = []
    for name, (segment, z0) in EXAMPLES.items():
        scan = resolve_scan(name)
        public, paths = inputs(args.controls, args.runs, name, scan, segment, z0)
        results.append(measure(public, paths, name, scan, z0))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
