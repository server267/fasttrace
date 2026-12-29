"""Repeat the three published comparisons using existing NPZs. No model is loaded."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from .sheet import compare, run_box
from .volume import resolve_scan


# The public segment and slab are fixed before any ink values are read.
EXAMPLES = {
    "PHerc0343": ("20261007213123-concat_w047-w048_R5B2_z9500-11000", 9700),
    "PHerc0306B": ("20261028110559-w074own_touchup_V5Rc", 9216),
    "PHerc0211": ("20261028201525-crop1711-lines123-v9", 8320),
}


def inputs(controls, runs, name, scan, segment, z0):
    """Select the exact published segment and only geometry-selected strips."""
    public = controls / f"CTL_{name}_{segment}.npz"
    if not public.is_file():
        raise FileNotFoundError(public)
    folder = runs / f"{name}_{z0}_c{scan['curl']}" / "v3near"
    paths = sorted(folder.glob("strip-*.npz"))
    if not paths:
        raise ValueError(f"No strip maps in {folder}. Use 'near' for this published grid.")
    return public, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--context", action="store_true", help="also read CT for XY sections")
    parser.add_argument("--catalogue", type=Path, help="use a local scan mirror")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (segment, z0) in EXAMPLES.items():
        scan = resolve_scan(name, args.catalogue)
        public, paths = inputs(args.controls, args.runs, name, scan, segment, z0)
        output = args.out / (name + ".jpg")
        with np.load(public) as sheet:
            result = compare(sheet, paths, output, 4, um=scan["um"], slab=run_box(paths[0].parent, z0),
                             scan=scan, context=args.context, segment=segment)
        print(name, result["correlation"], result["in_slab"], flush=True)


if __name__ == "__main__":
    main()
