"""Select by geometry before running any ink inference. Rank only after reading."""
import json
from pathlib import Path
import tempfile

import numpy as np

from . import bricks, rank
from .geometry import Grid, inward, sheets
from .reader import quarter


def faces(fraction, mode):
    """An inward-pointing normal puts the outside first at offset -8."""
    if mode == "both" or .2 <= fraction <= .8:
        return "fr"
    return "r" if (fraction > .8) == (mode == "other") else "f"


def save_map(path, grid, layers, reader, orders, area, fraction, um):
    """The centre image truncates after averaging. Ink rounds after reduction."""
    maps = {}
    for face in orders:
        scores = reader(layers, reverse=face == "r")
        maps[face] = np.rint(quarter(scores) * 255).astype(np.uint8)
    centre = quarter(layers[7:10].astype(np.float32).mean(0)).astype(np.uint8)
    info = dict(area=area, faces=orders, inward=round(float(fraction), 2),
                k=grid.step, um=um, on=[None, None])
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, info=json.dumps(info), x=grid.x, y=grid.y, z=grid.z,
                            c=centre, **maps)
    temporary.replace(path)


def selected(ranked, um, minimum, target):
    """Read whole strips until the cumulative target is reached."""
    if not ranked:
        return
    cell = (Grid.load(ranked[0][1]).step * um * 1e-4) ** 2
    total = 0.
    for count, path in ranked:
        area = count * cell
        if area < minimum:
            continue
        if total >= target:
            break
        total += area
        yield area, path


def prefetch(ranked, um, target, matrix):
    """The original prefetch loop uses a 2% cushion and no minimum-area filter."""
    needed = set()
    left = target * 1.02
    for count, path in ranked:
        grid = Grid.load(path)
        needed.update(bricks.touched(grid.transform(matrix)))
        left -= count * (grid.step * um * 1e-4) ** 2
        if left < 0:
            break
    return needed


def read_slab(options, scan, knots, mask, out, reader, alternate=None):
    """Store the ranked survey independently of any public validation sheet."""
    matrix = alternate["matrix"] if alternate else None
    destination = out.with_name(out.name + "_" + alternate["name"]) if alternate else out
    destination.mkdir(exist_ok=True)
    maps = destination / "v3"
    maps.mkdir(exist_ok=True)
    ranked = sheets(out)
    um = scan["um"]
    jobs = list(selected(ranked, um, options.minimum, options.area))
    pending = [(area, path) for area, path in jobs if not (maps / (path.name + ".npz")).exists()]
    if pending:
        needed = prefetch(ranked, um, options.area, matrix)
        box = None if alternate else json.loads((out / "box.json").read_text())
        folder = destination / "bricks"
        with tempfile.TemporaryDirectory(dir=options.scratch) as tmp:
            if not options.keep:
                folder = Path(tmp)
            if not (folder / "store.json").exists():
                bricks.fetch((alternate or scan)["ct"], folder, needed, options.ct_workers,
                             box, None if alternate else mask)
            store = bricks.Store.open(folder)
            for area, path in pending:
                grid = Grid.load(path)
                fraction, _ = inward(grid, knots)
                moved = grid.transform(matrix)
                orders = faces(fraction, options.faces)
                layers = store.layers(moved, options.reader_threads)
                save_map(maps / (path.name + ".npz"), moved, layers, reader, orders,
                         area, fraction, um)
                del layers
                print(f"{out.name} {path.name} {area:.2f} cm² {orders}", flush=True)
            del store
    rank.write_table([maps / (p.name + ".npz") for _, p in jobs], destination / "v3.tsv", um)
    (destination / "done").write_text("ok" if jobs else "no strips")
