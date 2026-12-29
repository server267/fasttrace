"""Small-crop sampler for inspecting a grid without building the packed store.

The survey itself uses bricks.Store.layers. This diagnostic path reproduces
the original dense surface, which smooths after interpolating the grid.
"""
import numba as nb
import numpy as np

from .geometry import nodes


def band(points, normals, valid, reach, step=3):
    """Keep the boundary and one in three interior points for chunk selection."""
    keep = valid.copy()
    row, col = np.ogrid[:keep.shape[0], :keep.shape[1]]
    keep[1:-1, 1:-1] &= ((row + col) % step == 0)[1:-1, 1:-1]
    count = max(3, int(2 * reach / 8) + 1)
    return np.concatenate([points[keep] + d * normals[keep]
                           for d in np.linspace(-reach, reach, count)])


@nb.njit(inline="always")
def bilinear(data, z, y, x, dy, dx):
    top = data[z, y, x] * (1 - dx) + data[z, y, x + 1] * dx
    bottom = data[z, y + 1, x] * (1 - dx) + data[z, y + 1, x + 1] * dx
    return top * (1 - dy) + bottom * dy


@nb.njit(parallel=True, fastmath=True)
def sample(data, points, normals, valid, offsets):
    """Require all eight neighbours inside the padded crop."""
    rows, cols = valid.shape
    out = np.zeros((len(offsets), rows, cols), np.uint8)
    for i in nb.prange(rows):
        for j in range(cols):
            if not valid[i, j]:
                continue
            for layer in range(len(offsets)):
                d = offsets[layer]
                z = points[i, j, 0] + d * normals[i, j, 0]
                y = points[i, j, 1] + d * normals[i, j, 1]
                x = points[i, j, 2] + d * normals[i, j, 2]
                iz, iy, ix = int(np.floor(z)), int(np.floor(y)), int(np.floor(x))
                if (min(iz, iy, ix) < 0 or iz + 1 >= data.shape[0]
                        or iy + 1 >= data.shape[1] or ix + 1 >= data.shape[2]):
                    continue
                front = bilinear(data, iz, iy, ix, y - iy, x - ix)
                back = bilinear(data, iz + 1, iy, ix, y - iy, x - ix)
                out[layer, i, j] = int(front * (1 - (z - iz)) + back * (z - iz) + .5)
    return out


def slab(volume, points, normals, valid, offsets, workers=1):
    """Sample offsets in full-resolution voxels along each dense normal."""
    reach = float(np.abs(offsets).max())
    low = np.floor(points[valid].min(0)).astype(int) - int(reach) - 2
    high = np.ceil(points[valid].max(0)).astype(int) + int(reach) + 3
    data = volume.crop(low, high, workers, band(points, normals, valid, reach + 1))
    return sample(data, (points - low).astype(np.float32), normals, valid,
                  np.asarray(offsets, np.float32))


def render(volume, grid, scale=2., half=12, workers=1):
    """Return a layer stack and mask at scale pixels per node."""
    points, normals, valid = nodes(grid, scale)
    if not valid.any():
        return None, valid
    offsets = np.arange(-half, half + 1)
    return slab(volume, points, normals, valid, offsets, workers), valid
