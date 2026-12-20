from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from kukkiri.detector import Detection

Box = tuple[int, int, int, int]

BOX_MERGE_IOU = 0.5
MASK_CONTAINMENT = 0.8
FACE_LABEL = 2
FACE_TRACK_SHARE = 0.5
SPAN_COVER = 0.7
ABSORB_COVER = 0.5
SPLIT_COVER = 0.5
FILL_AGREE = 0.7
CONFIDENT_SINGLE = 0.65
FILL_LOSS = 0.2


def is_face_track(tr: "Track") -> bool:
    return tr.face_frames > 0 and tr.face_score >= FACE_TRACK_SHARE * tr.score


def iou(a: Box, b: Box) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter == 0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _boxes_touch(a: Box, b: Box) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _same_region(a: Detection, b: Detection) -> bool:
    if a.mask is not None and b.mask is not None and a.mask.shape == b.mask.shape:
        if not _boxes_touch(a.box, b.box):
            return False
        common = np.count_nonzero(np.logical_and(a.mask, b.mask))
        if not common:
            return False
        na, nb = np.count_nonzero(a.mask), np.count_nonzero(b.mask)
        # Full-view and tile detections can differ in extent at the tile boundary.
        return (common > BOX_MERGE_IOU * (na + nb - common)
                or common >= MASK_CONTAINMENT * min(na, nb))
    return iou(a.box, b.box) > BOX_MERGE_IOU


def _drop_spanning(dets: list[Detection]) -> list[Detection]:
    """Keep separate parts when they explain a larger, redundant detection."""
    if len(dets) < 3:
        return dets
    areas = [np.count_nonzero(d.mask) if d.mask is not None else 0 for d in dets]
    keep = []
    for d, area in zip(dets, areas):
        # Confidence scores from differently scaled views need not be ordered.
        parts = [o.mask for o, size in zip(dets, areas)
                 if 0 < size < area and _boxes_touch(o.box, d.box) and o.mask.shape == d.mask.shape
                 and np.count_nonzero(np.logical_and(o.mask, d.mask)) >= SPAN_COVER * size]
        # Suppression must not discard pixels visible only in the whole-frame view.
        if len(parts) >= 2 and _inside(d.mask, np.logical_or.reduce(parts)) == 1:
            if any(np.count_nonzero(np.logical_and(a, b)) < 0.2 * min(np.count_nonzero(a), np.count_nonzero(b))
                   for i, a in enumerate(parts) for b in parts[i+1:]):
                continue
        keep.append(d)
    return keep


def merge_regions(dets: list[Detection]) -> list[Detection]:
    # Require agreement with every member. A chain of partial duplicates must
    # not fuse two otherwise independent objects into one LTX window.
    groups: list[list[Detection]] = []
    for d in _drop_spanning(dets):
        for group in groups:
            if all(_same_region(d, other) for other in group):
                group.append(d)
                break
        else:
            groups.append([d])
    out = []
    for g in groups:
        if len(g) == 1:
            out.append(g[0])
            continue
        box = (min(d.box[0] for d in g), min(d.box[1] for d in g), max(d.box[2] for d in g), max(d.box[3] for d in g))
        masks = [d.mask for d in g if d.mask is not None]
        mask = np.logical_or.reduce(masks) if masks and all(m.shape == masks[0].shape for m in masks) else None
        face = max((d.score for d in g if d.label == FACE_LABEL), default=-1.0)
        plain = max((d.score for d in g if d.label != FACE_LABEL), default=-1.0)
        label = FACE_LABEL if face >= plain else next(d.label for d in g if d.label != FACE_LABEL)
        out.append(Detection(box, max(d.score for d in g), label, mask))
    return out


def _inside(a: np.ndarray, b: np.ndarray) -> float:
    return np.count_nonzero(np.logical_and(a, b)) / max(np.count_nonzero(a), 1)


def _mask_iou(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    common = np.count_nonzero(np.logical_and(a, b))
    return common / max(np.count_nonzero(a) + np.count_nonzero(b) - common, 1)


def _mask_bounds(mask: np.ndarray) -> Box:
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8, copy=False))
    return x, y, x+w, y+h


def _between_masks(a: np.ndarray | None, b: np.ndarray | None, t: float) -> np.ndarray | None:
    """Move the nearer silhouette into the gap, in the mask's own coordinate system."""
    if a is None or not a.any():
        return b
    if b is None or not b.any():
        return a
    near = a if t < 0.5 else b
    if a.shape != b.shape:
        return near
    # Track boxes are full-resolution while cached masks are often downsampled.
    start, end = _mask_bounds(a), _mask_bounds(b)
    source = start if t < 0.5 else end
    target = tuple(round(x + t * (y - x)) for x, y in zip(start, end))
    if source == target:
        return near
    left, top, right, bottom = source
    x, y, x1, y1 = target
    if x1 <= x or y1 <= y:
        return near
    crop = near[top:bottom, left:right].astype(np.uint8, copy=False)
    moved = np.zeros_like(near)
    moved[y:y1, x:x1] = cv2.resize(crop, (x1-x, y1-y), interpolation=cv2.INTER_NEAREST_EXACT)
    return moved if moved.any() else near


def _split_parent(r: Detection, fi: int, matched: dict, regions: list) -> "Track | None":
    if r.mask is None or not r.mask.any():
        return None
    for ri, tr in matched.items():
        prev = tr.masks.get(fi - 1) if len(tr.seen) > 1 and tr.seen[-2] == fi - 1 else None
        part = regions[ri].mask
        if prev is None or part is None or prev.shape != r.mask.shape or part.shape != r.mask.shape:
            continue
        if _inside(r.mask, prev) >= SPLIT_COVER and _inside(part, prev) >= SPLIT_COVER and _inside(r.mask, part) < 0.2:
            return tr
    return None


def _fill_dip(tr: "Track", fi: int, mosaic_at=None) -> None:
    if tr.seen[-3:] != [fi - 2, fi - 1, fi]:
        return
    f = fi - 1
    a, m, b = tr.masks.get(f - 1), tr.masks.get(f), tr.masks.get(fi)
    if a is None or m is None or b is None or not (a.shape == m.shape == b.shape):
        return
    both = np.logical_and(a, b)
    if both.sum() < FILL_AGREE * np.logical_or(a, b).sum():
        return
    lost = np.logical_and(both, ~m)
    if lost.sum() < FILL_LOSS * both.sum() or (mosaic_at is not None and not mosaic_at(f, lost)):
        return
    tr.masks[f] = np.logical_or(m, lost)
    pa, pb, box = tr.boxes[f - 1], tr.boxes[fi], tr.boxes[f]
    common = (max(pa[0], pb[0]), max(pa[1], pb[1]), min(pa[2], pb[2]), min(pa[3], pb[3]))
    tr.raw_boxes[f] = box
    tr.boxes[f] = (min(box[0], common[0]), min(box[1], common[1]), max(box[2], common[2]), max(box[3], common[3]))


@dataclass
class Track:
    track_id: int
    boxes: dict[int, Box] = field(default_factory=dict)
    masks: dict[int, np.ndarray] = field(default_factory=dict)
    seen: list[int] = field(default_factory=list)
    face_frames: int = 0
    face_score: float = 0.0
    score: float = 0.0
    ltx_frames: set[int] = field(default_factory=set)
    absorbed_by: "Track | None" = field(default=None, repr=False)
    fade: dict[int, float] = field(default_factory=dict)
    split_from: "Track | None" = field(default=None, repr=False)
    raw_boxes: dict[int, Box] = field(default_factory=dict, repr=False)

    @property
    def start(self) -> int:
        return min(self.boxes)

    @property
    def end(self) -> int:
        return max(self.boxes)

    def predict(self, fi: int) -> Box:
        last = self.boxes[self.seen[-1]]
        if len(self.seen) < 2:
            return last
        p, c = self.seen[-2], self.seen[-1]
        v = (np.array(last, float) - np.array(self.raw_boxes.get(p, self.boxes[p]), float)) / (c - p)
        return tuple(int(round(x)) for x in np.array(last, float) + v * (fi - c))

    def add(self, fi: int, det: Detection) -> None:
        if self.seen:
            a = self.seen[-1]
            ba, bb = np.array(self.boxes[a], float), np.array(det.box, float)
            for f in range(a + 1, fi):
                t = (f - a) / (fi - a)
                self.boxes[f] = tuple(int(round(x)) for x in ba + t * (bb - ba))
                m = _between_masks(self.masks.get(a), det.mask, t)
                if m is not None:
                    self.masks[f] = m
        self.boxes[fi] = det.box
        self.face_frames += det.label == FACE_LABEL
        self.face_score += det.score if det.label == FACE_LABEL else 0.0
        self.score += det.score
        if det.mask is not None:
            self.masks[fi] = det.mask
        self.seen.append(fi)


class GappedTracker:

    def __init__(self, iou_threshold: float = 0.3, max_gap: int = 6, min_length: int = 2):
        self.iou_threshold, self.max_gap, self.min_length = iou_threshold, max_gap, min_length
        self.active: list[Track] = []
        self.confirmed: dict[int, int] = {}
        self.next_id = 0
        self.mosaic_at = None

    def push(self, fi: int, dets: list[Detection]) -> list[Track]:
        # RF scan has already fused tile and full-frame candidates. Applying
        # containment again to their unions can join previously distinct groups.
        regions = dets if all(d.fused for d in dets) else merge_regions(dets)
        used_t, used_r = set(), set()
        matched: dict[int, Track] = {}
        for box_of in (lambda tr: tr.predict(fi), lambda tr: tr.boxes[tr.seen[-1]]):
            pairs = []
            for ti, tr in enumerate(self.active):
                if ti in used_t:
                    continue
                box = box_of(tr)
                for ri, r in enumerate(regions):
                    if ri in used_r:
                        continue
                    overlap = iou(box, r.box)
                    if overlap > self.iou_threshold:
                        # Contours disambiguate equal boxes when detection order changes.
                        tie = _mask_iou(tr.masks.get(tr.seen[-1]), r.mask) if len(regions) > 1 or len(self.active) > 1 else 0
                        pairs.append((overlap, tie, ti, ri))
            for _, _, ti, ri in sorted(pairs, reverse=True):
                if ti in used_t or ri in used_r:
                    continue
                used_t.add(ti)
                used_r.add(ri)
                matched[ri] = self.active[ti]
                self.active[ti].add(fi, regions[ri])
                self.confirmed[self.active[ti].track_id] = fi
        for ti, tr in enumerate(self.active):
            if ti in used_t:
                tr.absorbed_by = None
            elif (m := tr.masks.get(tr.seen[-1])) is not None and m.any():
                tr.absorbed_by = next((t for ri, t in matched.items() if regions[ri].mask is not None
                                       and regions[ri].mask.shape == m.shape
                                       and np.logical_and(m, regions[ri].mask).sum() >= ABSORB_COVER * m.sum()), None)
        for tr in matched.values():
            _fill_dip(tr, fi, self.mosaic_at)
        for ri, r in enumerate(regions):
            if ri not in used_r:
                tr = Track(self.next_id)
                tr.split_from = _split_parent(r, fi, matched, regions)
                tr.add(fi, r)
                self.confirmed[tr.track_id] = fi
                self.active.append(tr)
                self.next_id += 1
        still, closed = [], []
        for tr in self.active:
            (closed if fi - self.confirmed[tr.track_id] > self.max_gap else still).append(tr)
        self.active = still
        return [t for t in map(self._close, closed) if t is not None]

    @staticmethod
    def hand_over(tr: Track, frames: int) -> None:
        ab = tr.absorbed_by
        if ab is None:
            return
        span = [f for f in range(tr.end - frames + 1, tr.end + 1) if f in tr.boxes]
        for k, f in enumerate(span):
            tr.fade[f] = min(tr.fade.get(f, 1.0), 1.0 - (k + 1) / (len(span) + 1))
            a, m = ab.masks.get(f), tr.masks.get(f)
            if a is not None and m is not None and a.shape == m.shape:
                ab.masks[f] = np.logical_or(a, m)

    @staticmethod
    def hand_in(tr: Track, frames: int) -> None:
        parent = tr.split_from
        if parent is None:
            return
        span = [f for f in range(tr.start, tr.start + frames) if f in tr.boxes]
        for k, f in enumerate(span):
            tr.fade[f] = min(tr.fade.get(f, 1.0), (k + 1) / (len(span) + 1))
            a, m = parent.masks.get(f), tr.masks.get(f)
            if a is not None and m is not None and a.shape == m.shape:
                parent.masks[f] = np.logical_or(a, m)

    def finish(self) -> list[Track]:
        closed, self.active = self.active, []
        return [t for t in map(self._close, closed) if t is not None]

    def _close(self, tr: Track) -> Track | None:
        self.confirmed.pop(tr.track_id, None)
        if tr.end - tr.start + 1 < self.min_length and not (tr.end == tr.start and tr.score >= CONFIDENT_SINGLE):
            return None
        return tr
