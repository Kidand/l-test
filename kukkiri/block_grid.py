"""Pixel-domain detector for square, integer-pitch, locally pixelated regions.

No model, image coordinates or temporal state are required. A detection consists of
a full-frame boolean mask, a heuristic confidence, and the measured pitch in pixels.
"""
from __future__ import annotations

from threading import local

import cv2
import numpy as np

_LOCAL = local()
_MIN_PITCH = 5
_MAX_PITCH = 64


def _edges(gray):
    if gray.strides[-1] != 1:
        gray = cv2.transpose(gray.T)
    d = cv2.absdiff(gray[:, 1:], gray[:, :-1])
    padded = cv2.copyMakeBorder(d, 0, 0, 1, 1, cv2.BORDER_REPLICATE)
    neighbors = cv2.add(padded[:, :-2], padded[:, 2:])
    cv2.max(neighbors, 5, dst=neighbors)
    peaks = d > neighbors
    # Exactly the zero-padded 5x1 unnormalised box filter: max value 5.
    h = gray.shape[0]
    hits = cv2.copyMakeBorder(peaks.view(np.uint8), 2, 2, 0, 0, cv2.BORDER_CONSTANT)
    runs = cv2.add(hits[:h], hits[1:h+1])
    for i in (2, 3, 4):
        cv2.add(runs, hits[i:h+i], dst=runs)
    aligned = cv2.copyMakeBorder(runs, 0, 0, 1, 1, cv2.BORDER_CONSTANT) >= 4
    row, col = np.divmod(np.flatnonzero(aligned), aligned.shape[1])
    same = np.diff(row) == 0
    spacing = np.diff(col)[same]
    starts = col[:-1][same]
    valid = (spacing >= _MIN_PITCH) & (spacing <= _MAX_PITCH)
    spacing, starts = spacing[valid], starts[valid]
    votes = np.bincount(spacing, minlength=_MAX_PITCH + 1)
    return aligned, spacing, starts, votes


def _integrals(gray):
    # Rectangle sums fit the signed range if the full image sum fits.
    h, w = gray.shape
    sd = cv2.CV_32S if h*w <= (2**31-1)//255 else cv2.CV_64F
    if getattr(_LOCAL, 'shape', None) != (h, w):
        _LOCAL.sum = np.empty((h+1,w+1),np.int32 if sd == cv2.CV_32S else np.float64)
        _LOCAL.sq = np.empty((h+1,w+1),np.float64)
        _LOCAL.shape = (h,w)
    return cv2.integral2(gray, _LOCAL.sum, _LOCAL.sq, sdepth=sd, sqdepth=cv2.CV_64F)


def _phases(edges, pitch):
    """Vote only with pairs separated by exactly one pitch."""
    _, spacing, starts, _ = edges
    votes = np.bincount(starts[spacing == pitch] % pitch, minlength=pitch)
    floor = max(2 * pitch, 2 * np.median(votes))
    return [int(i) for i in np.argsort(votes)[::-1][:3] if votes[i] >= floor]


def _components(gray, integrals, vertical, horizontal, pitch, x0, y0):
    """Evaluate coherence on the candidate lattice, not the full pixel grid."""
    h, w = gray.shape
    nx, ny = (w - x0) // pitch, (h - y0) // pitch
    if min(nx, ny) < 3:
        return
    xs = x0 + pitch * np.arange(nx + 1)
    ys = y0 + pitch * np.arange(ny + 1)
    # Fractions of each cell's four sides which contain a straight edge.
    v = vertical[y0:ys[-1], xs].reshape(ny, pitch, nx + 1).mean(axis=1)
    u = horizontal[ys, x0:xs[-1]].reshape(ny + 1, nx, pitch).mean(axis=2)
    vx = 0.5 * (v[:, :-1] + v[:, 1:])
    vy = 0.5 * (u[:-1, :] + u[1:, :])

    def mean(sat):
        # Ignore one pixel on each side because video codecs soften transitions.
        left, right = xs[:-1] + 1, xs[1:] - 1
        top, bottom = ys[:-1, None] + 1, ys[1:, None] - 1
        return (sat[bottom, right] - sat[top, right] - sat[bottom, left]
                + sat[top, left]) / (pitch - 2) ** 2

    variance = mean(integrals[1]) - mean(integrals[0]) ** 2
    flat = variance < 4.0**2
    supported = flat & (vx + vy >= 0.58)
    closed = cv2.morphologyEx(supported.astype(np.uint8), cv2.MORPH_CLOSE,
                             np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT,
                             borderValue=0)
    # Keep cells touching the frame edge even when closing erodes those edges.
    closed |= supported.astype(np.uint8)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, a, b = cv2.boundingRect(contour)
        if min(a, b) < 3 or a*b < 12:
            continue
        region = np.zeros((b, a), np.uint8)
        cv2.drawContours(region, [contour], 0, 1, -1, offset=(-x, -y))
        inside = region.astype(bool)
        crop = np.s_[y:y+b, x:x+a]
        if np.count_nonzero(supported[crop] & inside) < 10:
            continue
        sx = vx[crop][inside].mean()
        sy = vy[crop][inside].mean()
        smooth = flat[crop][inside].mean()
        if min(sx, sy) < 0.23 or smooth < 0.72:
            continue
        # Isolated codec edges can add one-cell spurs around an otherwise
        # rectangular mask. Trim sparse fringes before filling rectangle corners.
        cols = np.flatnonzero(inside.mean(axis=0) >= 0.40)
        rows = np.flatnonzero(inside.mean(axis=1) >= 0.40)
        if inside.mean() >= 0.78 and len(cols) and len(rows):
            core = np.s_[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
            if inside[core].mean() >= 0.92:
                region.fill(0)
                region[core] = 1
        mask = np.zeros(gray.shape, bool)
        mask[ys[y]:ys[y+b], xs[x]:xs[x+a]] = cv2.resize(
            region, (a*pitch, b*pitch), interpolation=cv2.INTER_NEAREST)
        confidence = min(0.995, 0.30 + 0.35*smooth + 0.50*min(sx, sy))
        yield mask, float(confidence), pitch


def detect_blocks(frame: np.ndarray) -> list[tuple[np.ndarray, float, int]]:
    """Detect square block grids in a uint8 H x W x 3 BGR frame."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected a uint8 BGR frame")
    if min(frame.shape[:2]) < 3 * _MIN_PITCH:
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return detect_luma(gray)


def detect_luma(gray: np.ndarray) -> list[tuple[np.ndarray, float, int]]:
    """Run the same test on a decoded full-range Y plane, skipping RGB conversion."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected a uint8 luminance plane")
    if min(gray.shape) < 3 * _MIN_PITCH:
        return []
    ex, ey = _edges(gray), _edges(gray.T)
    votes = np.minimum(ex[3], ey[3])
    integrals = None
    detections = []
    for p in np.argsort(votes)[::-1][:8]:
        pitch = int(p)
        if pitch < _MIN_PITCH or votes[p] < 2*pitch:
            continue
        xp, yp = _phases(ex, pitch), _phases(ey, pitch)
        if not xp or not yp:
            continue
        if integrals is None:
            integrals = _integrals(gray)
        for x in xp:
            for y in yp:
                candidates = _components(gray, integrals, ex[0], ey[0].T, pitch, x, y)
                for mask, score, size in candidates:
                    # Missing low-contrast edges can also vote for multiples of a pitch.
                    if any(np.count_nonzero(mask & other) > 0.5 * min(np.count_nonzero(mask), np.count_nonzero(other))
                           for other, _, _ in detections):
                        continue
                    detections.append((mask, score, size))
    return detections
