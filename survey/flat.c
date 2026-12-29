/* Flatten a node grid into a stack of CT layers. All vectors are z,y,x.
 * The Python caller supplies contiguous arrays and zero-initialized output. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const uint8_t *blocks;
    const int32_t *index;
    int depth, height, width;
} Scan;

/* A 128-cubed chunk contains 8 x 8 x 8 pages of 16-cubed voxels. */
static inline const uint8_t *page(const Scan *scan, int z, int y, int x) {
    if (z < 0 || y < 0 || x < 0)
        return NULL;
    int bz = z >> 7, by = y >> 7, bx = x >> 7;
    if (bz >= scan->depth || by >= scan->height || bx >= scan->width)
        return NULL;
    size_t slot = ((size_t)bz * scan->height + by) * scan->width + bx;
    int block = scan->index[slot];
    if (block < 0)
        return NULL;
    int local = (((z >> 4) & 7) * 8 + ((y >> 4) & 7)) * 8 + ((x >> 4) & 7);
    return scan->blocks + (size_t)block * 2097152 + local * 4096;
}

static inline float voxel(const Scan *scan, int z, int y, int x) {
    const uint8_t *data = page(scan, z, y, x);
    return data ? data[((z & 15) * 16 + (y & 15)) * 16 + (x & 15)] : 0.f;
}

static inline float mix(float a, float b, float weight) {
    return a + (b - a) * weight;
}

typedef struct {
    int z, y, x;
    const uint8_t *data;
} PageCache;

static inline float sample(const Scan *scan, PageCache *cache, float z, float y, float x) {
    if (z < 0 || y < 0 || x < 0)
        return 0.f;
    int iz = (int)z, iy = (int)y, ix = (int)x;
    int oz = iz & 15, oy = iy & 15, ox = ix & 15;
    z -= iz;
    y -= iy;
    x -= ix;
    float row[4];
    if (oz < 15 && oy < 15 && ox < 15) {
        /* All eight neighbours are on one page. Most consecutive samples
         * along a normal can share this lookup. */
        if ((iz >> 4) != cache->z || (iy >> 4) != cache->y || (ix >> 4) != cache->x) {
            cache->z = iz >> 4;
            cache->y = iy >> 4;
            cache->x = ix >> 4;
            cache->data = page(scan, iz, iy, ix);
        }
        if (!cache->data)
            return 0.f;
        const uint8_t *p = cache->data + (oz * 16 + oy) * 16 + ox;
        row[0] = mix(p[0], p[1], x);
        row[1] = mix(p[16], p[17], x);
        row[2] = mix(p[256], p[257], x);
        row[3] = mix(p[272], p[273], x);
    } else {
        for (int d = 0; d < 4; d++) {
            int rz = iz + (d >> 1), ry = iy + (d & 1);
            row[d] = mix(voxel(scan, rz, ry, ix), voxel(scan, rz, ry, ix + 1), x);
        }
    }
    return mix(mix(row[0], row[1], y), mix(row[2], row[3], y), z);
}

static inline int last(int index, int size) {
    return index < size ? index : size - 1;
}

void flat(const uint8_t *blocks, const int32_t *index, int nz, int ny, int nx,
          const float *points, const float *normals, const uint8_t *valid,
          int rows, int cols, int step, int half, uint8_t *out, int threads) {
    Scan scan = {blocks, index, nz, ny, nx};
    size_t width = (size_t)cols * step, plane = (size_t)rows * step * width;
    float inv = 1.f / step;
#ifndef _OPENMP
    (void)threads;
#else
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads)
#endif
    for (int i = 0; i < rows * step; i++) {
        PageCache cache = {-1, -1, -1, NULL};
        float u = i * inv;
        int a = last((int)u, rows), a1 = last(a + 1, rows);
        int near_row = last((int)(u + .5f), rows);
        u -= a;
        for (int j = 0; j < cols * step; j++) {
            float v = j * inv;
            int b = last((int)v, cols), b1 = last(b + 1, cols);
            if (!valid[(size_t)near_row * cols + last((int)(v + .5f), cols)])
                continue;
            v -= b;
            float w0 = (1 - u) * (1 - v), w1 = (1 - u) * v;
            float w2 = u * (1 - v), w3 = u * v;
            size_t r0 = ((size_t)a * cols + b) * 3, r1 = ((size_t)a * cols + b1) * 3;
            size_t r2 = ((size_t)a1 * cols + b) * 3, r3 = ((size_t)a1 * cols + b1) * 3;
            float p[3], n[3], length2 = 0;
            for (int c = 0; c < 3; c++) {
                p[c] = w0 * points[r0+c] + w1 * points[r1+c]
                     + w2 * points[r2+c] + w3 * points[r3+c];
                n[c] = w0 * normals[r0+c] + w1 * normals[r1+c]
                     + w2 * normals[r2+c] + w3 * normals[r3+c];
                length2 += n[c] * n[c];
            }
            float scale = 1.f / fmaxf(sqrtf(length2), 1e-6f);
            for (int layer = -half; layer <= half; layer++) {
                float offset = layer * scale;
                float value = sample(&scan, &cache, p[0] + offset * n[0],
                                     p[1] + offset * n[1], p[2] + offset * n[2]);
                out[(size_t)(layer + half) * plane + i * width + j] = (uint8_t)(value + .5f);
            }
        }
    }
}
