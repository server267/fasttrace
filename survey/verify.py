"""Compare two run directories without loading models, downloading data or reading CT."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import tifffile


def compare_nodes(left, right):
    """Compare masks exactly and use the largest Euclidean xyz error at a valid node."""
    valid = None
    squared = None
    for axis in "xyz":
        a, b = left[axis], right[axis]
        if a.shape != b.shape or (valid is not None and a.shape != valid.shape):
            raise ValueError(f"{axis} shape {a.shape} vs {b.shape}")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"nonfinite {axis} coordinates")
        if not np.array_equal(a > 0, b > 0):
            raise ValueError(f"{axis} validity mask differs")
        if valid is None:
            valid = a > 0
            squared = np.zeros(a.shape, np.float64)
        else:
            valid &= a > 0
        squared += (a.astype(np.float64) - b)**2
    if not valid.any():
        raise ValueError("no valid nodes")
    return float(np.sqrt(squared[valid].max()))


def check(reference, candidate, maps="v3"):
    """Match strips and maps by ID. Every face must independently meet the threshold."""
    errors = []
    report = dict(errors=errors, max_node_error=0., min_correlation=None, faces=0)

    def paired(folder, pattern):
        left = {p.name for p in (reference / folder).glob(pattern)}
        right = {p.name for p in (candidate / folder).glob(pattern)}
        report[folder] = dict(reference=len(left), candidate=len(right))
        if not left:
            errors.append(f"{folder} has no reference data")
        for key in sorted(left ^ right):
            errors.append(f"{folder}/{key} {'missing' if key in left else 'unexpected'}")
        return sorted(left & right)

    def coords(name, a, b):
        error = compare_nodes(a, b)
        report["max_node_error"] = max(report["max_node_error"], error)
        if error > .01:
            errors.append(f"{name} node displacement {error:.8g} voxels")

    def read_strip(root, name):
        return {k: tifffile.imread(root / "strips" / name / f"{k}.tif") for k in "xyz"}

    for name in paired("strips", "strip-*"):
        try:
            coords(name, read_strip(reference, name), read_strip(candidate, name))
        except (ValueError, KeyError, OSError) as exc:
            errors.append(f"{name} {exc}")

    for name in paired(maps, "*.npz"):
        try:
            with np.load(reference / maps / name) as a, np.load(candidate / maps / name) as b:
                coords(name, a, b)
                if a["c"].shape != b["c"].shape:
                    raise ValueError("centre image shapes differ")
                faces = set("fr").intersection(a.files)
                if not faces or faces != set("fr").intersection(b.files):
                    raise ValueError("missing or different face keys")
                for face in sorted(faces):
                    x, y = a[face], b[face]
                    if x.shape != y.shape or x.shape != a["c"].shape:
                        raise ValueError(f"{face} map shapes {x.shape} vs {y.shape}")
                    with np.errstate(invalid="ignore", divide="ignore"):
                        r = float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
                    if not np.isfinite(r):
                        raise ValueError(f"{face} undefined correlation")
                    report["faces"] += 1
                    previous = report["min_correlation"]
                    report["min_correlation"] = r if previous is None else min(r, previous)
                    if r < .99:
                        errors.append(f"{name} {face} correlation {r:.8g}")
        except (ValueError, KeyError, OSError) as exc:
            errors.append(f"{name} {exc}")
    report["passed"] = not errors
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--maps", choices=["v3", "v3near"], default="v3")
    args = parser.parse_args()
    report = check(args.reference, args.candidate, args.maps)
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
