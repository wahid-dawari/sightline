"""Turn tracks into events that a person can check against the footage.

Every event is something visible: where someone was, for how long, what they
carried, or that a watched spot changed. Nothing here guesses at intent.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .track import Track


@dataclass(frozen=True)
class Event:
    kind: str  # restricted_area, long_stay, carried_item, item_changed
    time: float
    people: tuple[int, ...]
    zone: str | None
    detail: str


@dataclass(frozen=True)
class Zone:
    """An area of the floor. The polygon uses fractions of the frame size."""

    name: str
    polygon: tuple[tuple[float, float], ...]
    restricted: bool = False
    max_seconds: float | None = None

    def contains(self, box: np.ndarray, shape) -> bool:
        feet = (float(box[0] + box[2]) / 2 / shape[1], float(box[3]) / shape[0])
        return cv2.pointPolygonTest(np.array(self.polygon, np.float32), feet, False) >= 0


class ZoneMonitor:
    """Records each person's route and raises area events."""

    def __init__(self, zones: list[Zone], settle: float = 0.5):
        self.zones, self.settle = zones, settle
        self.visits: dict[int, list[dict]] = {}
        self._open: dict[tuple[int, str], dict] = {}

    def update(self, tracks: list[Track], shape, time: float) -> list[Event]:
        events = []
        for zone in self.zones:
            for t in tracks:
                if not zone.contains(t.box, shape):
                    continue
                key = (t.id, zone.name)
                visit = self._open.get(key)
                if visit is None or time - visit["left"] > 2.0:
                    visit = self._open[key] = {"zone": zone.name, "entered": time, "left": time,
                                               "counted": False, "long": False}
                visit["left"] = time
                stayed = time - visit["entered"]
                if not visit["counted"] and stayed >= self.settle:  # ignore clipping a corner
                    visit["counted"] = True
                    self.visits.setdefault(t.id, []).append(visit)
                    if zone.restricted:
                        events.append(Event("restricted_area", time, (t.id,), zone.name,
                                            f"entered {zone.name}"))
                if zone.max_seconds and stayed > zone.max_seconds and not visit["long"]:
                    visit["long"] = True
                    events.append(Event("long_stay", time, (t.id,), zone.name,
                                        f"in {zone.name} for over {zone.max_seconds:g} s"))
        return events

    def route(self, track_id: int) -> list[dict]:
        visits = sorted(self.visits.get(track_id, []), key=lambda v: v["entered"])
        return [{k: v[k] for k in ("zone", "entered", "left")} for v in visits]


class ItemMonitor:
    """Links carried items to people and reports the ones on the alert list."""

    def __init__(self, alert: set[str], min_frames: int = 5):
        self.alert, self.min_frames = alert, min_frames

    def update(self, tracks: list[Track], items, time: float) -> list[Event]:
        events = []
        for item in items:
            cx, cy = (item.box[:2] + item.box[2:]) / 2
            holders = []
            for t in tracks:
                x1, y1, x2, y2 = t.box
                pad = 0.15 * (x2 - x1)
                if x1 - pad <= cx <= x2 + pad and y1 <= cy <= y2:
                    holders.append((abs(cx - (x1 + x2) / 2) / (x2 - x1), t.id, t))
            if not holders:
                continue
            holder = min(holders)[2]
            holder.items[item.label] += 1
            if item.label in self.alert and holder.items[item.label] == self.min_frames:
                events.append(Event("carried_item", time, (holder.id,), None, f"carrying {item.label}"))
        return events


@dataclass
class WatchSpot:
    """A shelf, table or case. Compares it before and after each visit."""

    name: str
    box: tuple[float, float, float, float]  # fractions of the frame
    settle: float = 1.0
    min_changed: float = 0.02  # share of the spot that must look different
    threshold: float = 25.0
    _reference: np.ndarray | None = field(default=None, repr=False)
    _clear_since: float | None = None
    _visitors: set = field(default_factory=set)
    _visited: bool = False

    def update(self, frame: np.ndarray, people: list[np.ndarray], tracks: list[Track], time: float) -> list[Event]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (np.array(self.box) * [w, h, w, h]).astype(int)

        def covers(b):
            return b[0] < x2 and b[2] > x1 and b[1] < y2 and b[3] > y1

        if any(covers(b) for b in people):
            self._clear_since, self._visited = None, True
            self._visitors |= {t.id for t in tracks if covers(t.box)}
            return []
        if self._clear_since is None:
            self._clear_since = time
        if time - self._clear_since < self.settle:
            return []

        patch = cv2.GaussianBlur(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        events = []
        if self._reference is None:
            self._reference = patch
        elif self._visited:
            difference = patch - self._reference
            difference -= np.median(difference)  # overall lighting change
            if (np.abs(difference) > self.threshold).mean() >= self.min_changed:
                events.append(Event("item_changed", time, tuple(sorted(self._visitors)), self.name,
                                    f"{self.name} looks different after this visit"))
            self._reference = patch
        else:
            self._reference = 0.95 * self._reference + 0.05 * patch
        self._visited, self._visitors = False, set()
        return events
