"""Display CT without using ink scores to select a cross-section."""
from contextlib import closing

import cv2
import numpy as np

from .volume import Volume


def papyrus(image, limits):
    """A common CT display window brings out fibres without altering the scores."""
    low, high = limits
    if high <= low:
        return image.copy()
    return np.clip((image.astype(np.float32) - low) * (255 / (high - low)), 0, 255).astype(np.uint8)


def panel(image, title):
    """Place labels above the data so they never cover the papyrus or enter the mask."""
    banner = np.full((36, image.shape[1]), 26, np.uint8)
    cv2.putText(banner, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .62, 240, 1, cv2.LINE_AA)
    return np.vstack((banner, image))


def write_image(path, image):
    options = [cv2.IMWRITE_JPEG_QUALITY, 94] if path.suffix.lower() in (".jpg", ".jpeg") else []
    if not cv2.imwrite(str(path), image, options):
        raise OSError("Could not write comparison image")


def crossings(grid, plane):
    """Intersect valid grid triangles with a fixed z plane, returning segments in xy."""
    x, y, z = (grid[key] for key in "xyz")
    valid = (x > 0) & (y > 0) & (z > 0)
    corners = ((0, 0), (0, 1), (1, 1), (1, 0))
    low = z <= plane
    # Restrict the Python loop to cells that straddle the cut.
    side = low[:-1, :-1]
    mixed = (side != low[1:, 1:]) | (side != low[1:, :-1]) | (side != low[:-1, 1:])
    for i, j in np.argwhere(mixed):
        vertices = [(i + dy, j + dx) for dy, dx in corners]
        for triangle in ((0, 1, 2), (0, 2, 3)):
            nodes = [vertices[k] for k in triangle]
            if not all(valid[node] for node in nodes):
                continue
            hits = []
            for a, b in zip(nodes, nodes[1:] + nodes[:1]):
                if low[a] != low[b]:
                    t = (plane - z[a]) / (z[b] - z[a])
                    hits.append([x[a] + t * (x[b] - x[a]), y[a] + t * (y[b] - y[a])])
            if len(hits) == 2:
                yield np.array(hits)


def companion_views(output, scan, sheet, paths, counts, matches, limits):
    """Render a whole contributing strip and an XY cut near the middle of the overlap."""
    winner = paths[int(np.argmax(counts))]
    whole = output.with_name(output.stem + "-strip.jpg")
    with np.load(winner) as strip:
        write_image(whole, papyrus(strip["c"], limits))

    # Use an actual match near the componentwise median. A median alone can
    # fall in empty space between two disconnected pieces.
    centre = np.median(matches, axis=0)
    point = matches[np.argmin(np.sum((matches - centre)**2, axis=1))]
    z, y, x = map(int, np.rint(point))
    width = 512
    x0, y0 = x - width // 2, y - width // 2
    with closing(Volume(scan["ct"], 1)) as volume:
        ct = volume.crop((z, y0, x0), (z + 1, y0 + width, x0 + width), 1)[0]
    if not ct.any():
        raise ValueError("No CT at the matched XY section")
    view = papyrus(ct, np.percentile(ct[ct > 0], [2, 99.5]))
    view = cv2.resize(view, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    def overlay(title, lines, colour):
        image = cv2.cvtColor(panel(view, f"{title}   /   XY   z = {z}"), cv2.COLOR_GRAY2BGR)
        offset = np.array([.5, image.shape[0] - view.shape[0] + .5])
        for line in lines:
            a, b = np.rint(2 * (line - [x0, y0]) + offset).astype(np.int32)
            cv2.line(image, tuple(a), tuple(b), colour, 2, cv2.LINE_AA)
        return image

    def strip_lines():
        for path, count in zip(paths, counts):
            if count:
                with np.load(path) as strip:
                    yield from crossings(strip, z)

    left = overlay("Published sheet", crossings(sheet, z), (0, 211, 255))
    right = overlay("FastTrace strips", strip_lines(), (225, 240, 40))
    section = output.with_name(output.stem + "-xy.jpg")
    write_image(section, np.hstack([left, right]))
    return dict(xy=section.name, strip=whole.name, strip_source=winner.name,
                z=z, x0=x0, y0=y0, side_voxels=width)
