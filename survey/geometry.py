"""Surface grids are stored as x,y,z TIFFs. Sampling vectors are in z,y,x order."""
from dataclasses import dataclass
import json

import cv2
import numpy as np
from scipy import ndimage
import tifffile

from .volume import parallel_map


@dataclass
class Grid:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    step: int

    @property
    def xyz(self):
        return self.x, self.y, self.z

    @property
    def valid(self):
        return (self.x > 0) & (self.y > 0) & (self.z > 0)

    @classmethod
    def load(cls, folder, default_step=8):
        arrays = [tifffile.imread(folder / f"{a}.tif").astype(np.float32) for a in "xyz"]
        scale = json.loads((folder / "meta.json").read_text()).get("scale", 1 / default_step)
        step = round(1 / float(scale[0] if isinstance(scale, list) else scale))
        grid = cls(*arrays, step)
        invalid = ~grid.valid
        for array in arrays:
            array[invalid] = -1
        return grid

    def transform(self, matrix):
        """Map published xyz into another reconstruction via its inverse affine."""
        if matrix is None:
            return self
        affine = np.asarray(matrix)
        points = np.stack(self.xyz, -1).astype(np.float64)
        points = (points - affine[:, 3]) @ np.linalg.inv(affine[:, :3]).T
        coords = [np.where(self.x > 0, points[..., i], -1).astype(np.float32)
                  for i in range(3)]
        return Grid(*coords, self.step)


def nodes(grid, scale=1):
    """Fill holes before interpolation. Keep the original mask for sampling."""
    x, y, z = grid.xyz
    valid = (x >= 0) & (y >= 0) & (z >= 0)
    height, width = valid.shape
    points = np.stack([z, y, x], -1).astype(np.float32)
    if not valid.all():
        _, labels = cv2.distanceTransformWithLabels(
            (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        nearest = np.zeros(labels.max() + 1, np.int64)
        nearest[labels[valid]] = np.flatnonzero(valid)
        points = points.reshape(-1, 3)[nearest[labels]]
    points = np.ascontiguousarray(points)
    if scale != 1:
        cols, rows = np.meshgrid(np.minimum(np.arange(int(width * scale), dtype=np.float32)
                                            / scale, width - 1),
                                 np.minimum(np.arange(int(height * scale), dtype=np.float32)
                                            / scale, height - 1))
        points = cv2.remap(points, cols, rows, cv2.INTER_LINEAR)
        valid = cv2.remap(valid.astype(np.uint8), cols, rows, cv2.INTER_NEAREST).astype(bool)
    smooth = cv2.GaussianBlur(points, (0, 0), 3.0 * scale)
    normals = np.cross(np.gradient(smooth, axis=1), np.gradient(smooth, axis=0))
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-6)
    return points, normals.astype(np.float32), valid


def inward(grid, knots):
    """Return share of normals pointing at the axis and median absolute cosine."""
    points, normals, valid = nodes(grid)
    z = points[..., 0]
    centre = np.stack([z, np.interp(z, knots[:, 0], knots[:, 2]),
                       np.interp(z, knots[:, 0], knots[:, 1])], -1)
    radial = centre - points
    radial[..., 0] = 0
    radial /= np.linalg.norm(radial, axis=-1, keepdims=True) + 1e-6
    cosine = (normals * radial).sum(-1)[valid]
    return float((cosine > 0).mean()), float(np.median(np.abs(cosine)))


def upright(z, valid, sigma=2.0):
    """Differentiate the Gaussian-smoothed height divided by smoothed coverage."""
    weight = valid.astype(np.float32)
    height = np.where(valid, z - float(z[valid].mean()), 0).astype(np.float32)

    def smooth(data, dy=0, dx=0):
        tmp = ndimage.gaussian_filter1d(data, sigma, axis=0, order=dy, mode="constant")
        return ndimage.gaussian_filter1d(tmp, sigma, axis=1, order=dx, mode="constant")

    mass = smooth(weight) + 1e-6
    mean = smooth(height) / mass
    vertical = (smooth(height, dy=1) - mean * smooth(weight, dy=1)) / mass
    horizontal = (smooth(height, dx=1) - mean * smooth(weight, dx=1)) / mass
    slope = np.hypot(vertical, horizontal)
    return np.where(valid, vertical / np.maximum(slope, 1e-6), 0), slope


def split(grid, minimum_nodes):
    """Cut at reversals of z. Rotate reversed strips 180 degrees to preserve the face."""
    valid = grid.valid
    if not valid.any():
        return
    cosine, slope = upright(grid.z, valid)
    for sign in (1, -1):
        keep = valid & (cosine * sign > .6) & (slope / grid.step > .35)
        opened = ndimage.binary_opening(keep, iterations=1)
        labels, count = ndimage.label(opened, np.ones((3, 3)))
        if not count:
            continue
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        for label, box in enumerate(ndimage.find_objects(labels), 1):
            if sizes[label] < minimum_nodes:
                continue
            region = labels[box] == label
            closed = ndimage.binary_closing(np.pad(region, 2), iterations=2)
            inside = closed[2:-2, 2:-2] & valid[box]
            arrays = [np.where(inside, a[box], -1).astype(np.float32) for a in grid.xyz]
            if sign < 0:
                arrays = [a[::-1, ::-1] for a in arrays]
            yield Grid(*arrays, grid.step), box, sign < 0


def clean(pieces, output, scan, minimum, workers):
    """Number strips in sorted piece order, independent of the worker schedule."""
    output.mkdir()
    um = scan["um"]

    def process(piece):
        grid = Grid.load(piece)
        cell = (grid.step * um * 1e-4) ** 2
        return piece.name, cell, list(split(grid, minimum / cell))

    lines = []
    for source, cell, strips in parallel_map(process, sorted(pieces.glob("piece-*")), workers):
        for strip, (rows, cols), turned in strips:
            folder = output / f"strip-{len(lines):04d}"
            folder.mkdir()
            valid = strip.x > 0
            area = float(valid.sum() * cell)
            for axis, data in zip("xyz", strip.xyz):
                tifffile.imwrite(folder / f"{axis}.tif", data, compression="zlib")
            bounds = [[float(fn(a[valid])) for a in strip.xyz] for fn in (np.min, np.max)]
            meta = dict(type="seg", format="tifxyz", scale=[1 / strip.step] * 2, bbox=bounds,
                        area_cm2=round(area, 3), voxel_um=um, scroll=scan["scroll"],
                        source=source, turned=turned)
            (folder / "meta.json").write_text(json.dumps(meta))
            lines.append(json.dumps(dict(id=folder.name, piece=source, cm2=round(area, 2),
                                         rows=[rows.start, rows.stop], cols=[cols.start, cols.stop],
                                         turned=turned)))
    (output / "strips.jsonl").write_text("\n".join(lines))


def sheets(out):
    """Rank by valid nodes, breaking ties by descending strip name."""
    return sorted(((float((tifffile.imread(p / "x.tif") > 0).sum()), p)
                   for p in (out / "strips").glob("strip-*")), reverse=True)
