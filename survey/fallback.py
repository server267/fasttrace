"""Numba sampler for installations without libflat.so. Missing neighbours are zero."""
import numba as nb
import numpy as np


@nb.njit(inline="always")
def voxel(data, index, z, y, x):
    bz, by, bx = z >> 7, y >> 7, x >> 7
    if (z < 0 or y < 0 or x < 0 or bz >= index.shape[0]
            or by >= index.shape[1] or bx >= index.shape[2]):
        return 0.0
    slot = index[bz, by, bx]
    if slot < 0:
        return 0.0
    page = (((z >> 4) & 7) * 8 + ((y >> 4) & 7)) * 8 + ((x >> 4) & 7)
    offset = ((z & 15) * 16 + (y & 15)) * 16 + (x & 15)
    return float(data[slot, page * 4096 + offset])


@nb.njit(inline="always")
def row(data, index, z, y, x, fraction):
    return (voxel(data, index, z, y, x) * (1 - fraction)
            + voxel(data, index, z, y, x + 1) * fraction)


@nb.njit(inline="always")
def trilinear(data, index, z, y, x):
    iz, iy, ix = int(np.floor(z)), int(np.floor(y)), int(np.floor(x))
    dz, dy, dx = z - iz, y - iy, x - ix
    front = (row(data, index, iz, iy, ix, dx) * (1 - dy)
             + row(data, index, iz, iy + 1, ix, dx) * dy)
    back = (row(data, index, iz + 1, iy, ix, dx) * (1 - dy)
            + row(data, index, iz + 1, iy + 1, ix, dx) * dy)
    return front * (1 - dz) + back * dz


@nb.njit(parallel=True, nogil=True, fastmath=True)
def sample(data, index, points, normals, valid, step, half, out):
    height, width = valid.shape
    inv = np.float32(1.0 / step)
    for i in nb.prange(height * step):
        u = i * inv
        a = min(int(u), height - 1)
        a1 = min(a + 1, height - 1)
        dy = np.float32(u - a)
        near = min(int(u + .5), height - 1)
        point = np.empty(3, np.float32)
        normal = np.empty(3, np.float32)
        for j in range(width * step):
            v = j * inv
            b = min(int(v), width - 1)
            if not valid[near, min(int(v + .5), width - 1)]:
                continue
            b1 = min(b + 1, width - 1)
            dx = np.float32(v - b)
            w0, w1 = (1 - dy) * (1 - dx), (1 - dy) * dx
            w2, w3 = dy * (1 - dx), dy * dx
            length2 = np.float32(0)
            for c in range(3):
                point[c] = (w0 * points[a, b, c] + w1 * points[a, b1, c]
                            + w2 * points[a1, b, c] + w3 * points[a1, b1, c])
                normal[c] = (w0 * normals[a, b, c] + w1 * normals[a, b1, c]
                             + w2 * normals[a1, b, c] + w3 * normals[a1, b1, c])
                length2 += normal[c] * normal[c]
            scale = np.float32(1) / max(np.sqrt(length2), np.float32(1e-6))
            for layer in range(-half, half + 1):
                z = point[0] + layer * scale * normal[0]
                y = point[1] + layer * scale * normal[1]
                x = point[2] + layer * scale * normal[2]
                out[layer + half, i, j] = int(trilinear(data, index, z, y, x) + .5)


def flatten(data, index, points, normals, valid, step, half, out, threads):
    nb.set_num_threads(min(threads, nb.config.NUMBA_NUM_THREADS))
    sample(data, index, points, normals, valid, step, half, out)
