"""Rank windows by aligned pen-width marks. These scores are search hints."""
import json

import cv2
import numpy as np


def marks(ink, valid, mm):
    """Return x,y,width,height in mm and peak score for each candidate mark."""
    smooth = cv2.GaussianBlur(ink.astype(np.float32) / 255, (0, 0), .06 / mm)
    binary = ((smooth > .53) & valid).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    result = []
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5) * mm
    for label in range(1, count):
        x, y, width, height, size = stats[label]
        w, h, area = width * mm, height * mm, size * mm * mm
        if not (1.1 <= max(w, h) <= 9 and min(w, h) >= .35 and .45 <= area <= 14):
            continue
        box = np.s_[y:y+height, x:x+width]
        inside = labels[box] == label
        pen = 2 * float(np.percentile(distance[box][inside], 90))
        if not .22 <= pen <= 1.5:
            continue
        peak = float(smooth[box][inside].max())
        if peak < .62:
            continue
        # A long component may contain touching letters.
        parts = max(1, round(max(w, h) / 3.2))
        for i in range(parts):
            cx = x + width * (i + .5) / parts if w >= h else x + width / 2
            cy = y + height * (i + .5) / parts if h > w else y + height / 2
            result.append((cx * mm, cy * mm, w / parts if w >= h else w,
                           h / parts if h > w else h, peak))
    return np.array(result).reshape(-1, 5)


def longest_line(candidates):
    """Maximum distinct 2.2 mm slots in a 40 by 5 mm band."""
    if len(candidates) < 2:
        return len(candidates)
    best = 0
    x, y = candidates[:, 0], candidates[:, 1]
    for turn in (0, 90):
        for tilt in range(-12, 13, 4):
            angle = np.deg2rad(turn + tilt)
            u = x * np.cos(angle) + y * np.sin(angle)
            v = -x * np.sin(angle) + y * np.cos(angle)
            for start, centre in zip(u, v):
                hit = (np.abs(v - centre) < 2.5) & (u >= start - .1) & (u < start + 40.)
                if hit.sum() > best:
                    best = max(best, len(np.unique(np.floor((u[hit] - start) / 2.2))))
    return best


def windows(ink, centre, um):
    """Score 26 mm windows every 8 mm. Coordinates refer to the reduced ink map."""
    mm = 4e-3 * um
    width, step = int(26 / mm), int(8 / mm)
    height, cols = ink.shape
    valid = cv2.erode((centre > 0).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    candidates = marks(ink, valid, mm)
    cx, cy = candidates[:, 0], candidates[:, 1]
    for y in range(0, max(1, height - width + step), step):
        for x in range(0, max(1, cols - width + step), step):
            box = np.s_[y:y+width, x:x+width]
            mask = valid[box]
            area = mask.sum() * mm * mm / 100
            if area < .3:
                continue
            inside = ((cx >= x * mm) & (cx < (x + width) * mm)
                      & (cy >= y * mm) & (cy < (y + width) * mm))
            selected = candidates[inside]
            fraction = round(float((ink[box][mask] > 135).mean()), 4)
            yield (longest_line(selected), len(selected), fraction, y, min(height, y+width),
                   x, min(cols, x+width), round(float(area), 2))


def write_table(paths, output, um):
    rows = []
    for path in paths:
        with np.load(path) as data:
            fraction = json.loads(str(data["info"]))["inward"]
            for face in "fr":
                if face not in data:
                    continue
                written = int((fraction > .5) == (face == "f"))
                for line, count, share, y0, y1, x0, x1, area in windows(data[face], data["c"], um):
                    rows.append((line, count, share, face, written, area,
                                 y0, y1, x0, x1, path.stem))
    rows.sort(key=lambda row: (-row[0], -row[1]))
    with output.open("w") as stream:
        stream.write("line\tmarks\tink\tface\twritten_side\tcm2\ty0\ty1\tx0\tx1\tid\n")
        for row in rows:
            stream.write("\t".join(map(str, row)) + "\n")
