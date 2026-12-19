"""Multi-person tracking.

Follows ByteTrack's idea: match confident detections first, then use the weak
ones to keep existing tracks alive through partial occlusion. Tracks that are
lost for longer are joined again by clothing colour and plausible movement.
"""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .describe import Appearance
from .detect import Detection


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.prod(np.clip(high - low, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)  # noqa: E731
    return overlap / (area(a)[:, None] + area(b)[None] - overlap + 1e-9)


class Kalman:
    """Constant-velocity filter over (center x, center y, width, height)."""

    F = np.eye(8) + np.eye(8, k=4)

    def __init__(self, box: np.ndarray):
        self.x = np.concatenate([self.measure(box), np.zeros(4)])
        self.P = np.diag([1.0] * 4 + [4.0] * 4) * self.noise(0.05) ** 2

    @staticmethod
    def measure(box):
        return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]])

    def noise(self, scale: float) -> float:
        return max(self.x[3] * scale, 1.0)

    def predict(self) -> None:
        q = np.array([self.noise(0.05)] * 4 + [self.noise(0.01)] * 4) ** 2
        self.x = self.F @ self.x
        self.x[2:4] = np.maximum(self.x[2:4], 2)
        self.P = self.F @ self.P @ self.F.T + np.diag(q)

    def update(self, box: np.ndarray) -> None:
        S = self.P[:4, :4] + np.eye(4) * self.noise(0.05) ** 2
        K = np.linalg.solve(S, self.P[:4]).T
        self.x = self.x + K @ (self.measure(box) - self.x[:4])
        self.P = self.P - K @ self.P[:4]

    @property
    def box(self) -> np.ndarray:
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


@dataclass(eq=False)
class Track:
    id: int
    kalman: Kalman
    start: float
    last_seen: float
    hits: int = 1
    appearance: Appearance = field(default_factory=Appearance)
    path: list[tuple[float, np.ndarray]] = field(default_factory=list)  # (time, box)
    items: Counter = field(default_factory=Counter)

    @property
    def box(self) -> np.ndarray:
        return self.path[-1][1]


class Tracker:
    def __init__(self, *, high=0.5, max_gap=1.0, min_hits=5, relink_gap=8.0, relink_similarity=0.8,
                 exit_similarity=0.93, min_similarity=0.55):
        self.high, self.max_gap, self.min_hits = high, max_gap, min_hits
        self.relink_gap, self.relink_similarity = relink_gap, relink_similarity
        self.active: list[Track] = []
        self.lost: list[Track] = []
        self.finished: list[Track] = []
        self.exit_similarity, self.min_similarity = exit_similarity, min_similarity
        self._next_id = 1

    def update(self, detections: list[Detection], frame: np.ndarray, time: float) -> list[Track]:
        """Advance one frame and return the confirmed tracks visible in it."""
        for t in self.active:
            t.kalman.predict()
        strong = [d for d in detections if d.score >= self.high]
        weak = [d for d in detections if d.score < self.high]
        rest, strong = self._associate(self.active, strong, 0.2, frame, time)
        self._associate([t for t in rest if time - t.last_seen < 0.5], weak, 0.4, frame, time)

        for d in strong:
            self.active.append(Track(0, Kalman(d.box), time, time, path=[(time, d.box)]))
        visible = [t for t in self.active if t.last_seen == time]
        self._sample_appearance(visible, frame)
        for t in visible:
            # Wait for an unobstructed view, so that relinking has colours to compare.
            if t.id == 0 and t.hits >= self.min_hits * (1 if t.appearance.samples else 5):
                self._confirm(t, time, frame.shape)
        self._retire(time)
        return [t for t in self.active if t.id and t.last_seen == time]

    def close(self) -> list[Track]:
        self.finished += [t for t in self.active + self.lost if t.id]
        self.active, self.lost = [], []
        return sorted(self.finished, key=lambda t: t.id)

    def _associate(self, tracks, detections, min_iou, frame, time):
        if not tracks or not detections:
            return tracks, detections
        iou = iou_matrix(np.array([t.kalman.box for t in tracks]), np.array([d.box for d in detections]))
        allowed = iou >= min_iou
        benefit = iou.copy()
        # Where a match is ambiguous, let clothing colour help decide it.
        contested = (allowed.sum(1) > 1)[:, None] | (allowed.sum(0) > 1)[None]
        for i, j in zip(*np.nonzero(allowed & (contested | (iou < 0.5))), strict=True):
            known = tracks[i].appearance
            if known.samples >= self.min_hits:
                seen = Appearance()
                seen.add(frame, detections[j].box)
                if seen.samples:
                    similarity = known.similarity(seen)
                    benefit[i, j] += similarity - 1
                    allowed[i, j] = similarity >= self.min_similarity
        used_t, used_d = set(), set()
        for i, j in zip(*linear_sum_assignment(np.where(allowed, -benefit, 10)), strict=True):
            if allowed[i, j]:
                t, box = tracks[i], detections[j].box
                t.kalman.update(box)
                t.path.append((time, box))
                t.last_seen, t.hits = time, t.hits + 1
                used_t.add(i)
                used_d.add(j)
        return ([t for i, t in enumerate(tracks) if i not in used_t],
                [d for j, d in enumerate(detections) if j not in used_d])

    @staticmethod
    def _sample_appearance(visible, frame):
        """Skip people who overlap, since their colours would mix."""
        boxes = np.array([t.box for t in visible]).reshape(-1, 4)
        overlap = iou_matrix(boxes, boxes)
        np.fill_diagonal(overlap, 0)
        for t, o in zip(visible, overlap, strict=True):
            if not len(o) or o.max() < 0.1:
                t.appearance.add(frame, t.box)

    def _confirm(self, new: Track, time: float, shape) -> None:
        """Give a track an id: an old one if it continues a lost track."""
        best, best_score = None, 0.0
        unseen = [t for t in self.active if t.id and t.last_seen < time]
        for old in self.lost + unseen:
            # A new track may start just before the old one ends.
            gap = max(new.start - old.last_seen, 0)
            if gap > self.relink_gap or not (old.appearance.samples and new.appearance.samples):
                continue
            (x1, y1, x2, y2), b = old.box, new.path[0][1]
            height = max(y2 - y1, b[3] - b[1])
            distance = np.hypot((x1 + x2 - b[0] - b[2]) / 2, y2 - b[3])
            if distance > height * (0.5 + gap):  # about one body height per second
                continue
            score = old.appearance.similarity(new.appearance)
            # Someone lost mid-scene was probably just hidden. Someone who left the
            # picture may be replaced by a different person, so ask for a closer match.
            left = x1 < 3 or y1 < 3 or x2 > shape[1] - 3 or y2 > shape[0] - 3
            needed = self.exit_similarity if left else self.relink_similarity
            if score > max(best_score, needed):
                best, best_score = old, score
        if best is None:
            new.id, self._next_id = self._next_id, self._next_id + 1
            return
        (self.lost if best in self.lost else self.active).remove(best)
        new.id, new.start, new.hits = best.id, best.start, best.hits + new.hits
        new.path = [p for p in best.path if p[0] < new.path[0][0]] + new.path
        new.items = best.items + new.items
        new.appearance.merge(best.appearance)

    def _retire(self, time):
        gone = [t for t in self.active if time - t.last_seen > (self.max_gap if t.id else 0.3)]
        self.active = [t for t in self.active if t not in gone] if gone else self.active
        self.lost += [t for t in gone if t.id]
        self.finished += [t for t in self.lost if time - t.last_seen > self.relink_gap]
        self.lost = [t for t in self.lost if time - t.last_seen <= self.relink_gap]
