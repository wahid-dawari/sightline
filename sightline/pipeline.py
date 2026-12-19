"""Run everything over one video and save searchable results."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .describe import COLORS
from .events import Event, ItemMonitor, WatchSpot, Zone, ZoneMonitor
from .track import Track, Tracker


@dataclass
class Config:
    zones: list[Zone] = field(default_factory=list)
    watch: list[WatchSpot] = field(default_factory=list)
    alert_items: set[str] = field(default_factory=lambda: {"knife", "baseball bat"})
    fps: float = 10

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text())
        return cls(
            zones=[Zone(**{**z, "polygon": tuple(map(tuple, z["polygon"]))}) for z in raw.get("zones", [])],
            watch=[WatchSpot(w["name"], tuple(w["box"])) for w in raw.get("watch", [])],
            alert_items=set(raw.get("alert_items", ["knife", "baseball bat"])), fps=raw.get("fps", 10),
        )


def frames(path: str | Path, fps: float):
    """Yield (time, frame), skipping frames to get close to the requested rate."""
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise ValueError(f"cannot open video: {path}")
    native = video.get(cv2.CAP_PROP_FPS) or fps
    step, i = max(1, round(native / fps)), 0
    while video.grab():
        if i % step == 0:
            ok, frame = video.retrieve()
            if ok:
                yield i / native, frame
        i += 1
    video.release()


def blur_heads(frame: np.ndarray, boxes) -> np.ndarray:
    """Blur the top of every person box. Only blurred images are ever saved."""
    out = frame.copy()
    h, w = frame.shape[:2]
    for x1, y1, x2, y2 in boxes:
        pad = 0.04 * (y2 - y1)
        ya, yb = int(max(y1 - pad, 0)), int(min(y1 + 0.22 * (y2 - y1), h))
        xa, xb = int(max(x1 - pad, 0)), int(min(x2 + pad, w))
        if yb - ya > 2 and xb - xa > 2:
            patch = out[ya:yb, xa:xb]
            small = cv2.resize(patch, (max(2, (xb - xa) // 24), max(2, (yb - ya) // 24)), interpolation=cv2.INTER_AREA)
            out[ya:yb, xa:xb] = cv2.resize(small, (xb - xa, yb - ya), interpolation=cv2.INTER_LINEAR)
    return out


@dataclass
class Result:
    tracks: list[Track]
    events: list[Event]
    routes: dict[int, list[dict]]
    thumbnails: dict[int, np.ndarray]
    background: np.ndarray | None

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        (folder / "people").mkdir(parents=True, exist_ok=True)
        for old in (folder / "people").glob("*.jpg"):
            old.unlink()
        h, w = self.background.shape[:2]
        cv2.imwrite(str(folder / "scene.jpg"), self.background)
        people = []
        for t in self.tracks:
            cv2.imwrite(str(folder / "people" / f"{t.id}.jpg"), self.thumbnails[t.id])
            people.append({
                "id": t.id, "start": round(t.start, 1), "end": round(t.last_seen, 1),
                "upper": {c: round(float(v), 3) for c, v in zip(COLORS, t.appearance.upper, strict=True) if v > 0.02},
                "lower": {c: round(float(v), 3) for c, v in zip(COLORS, t.appearance.lower, strict=True) if v > 0.02},
                "items": {k: n for k, n in t.items.items() if n >= 5},
                "route": [{k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()}
                          for r in self.routes[t.id]],
                "path": [[round(float(b[0] + b[2]) / 2 / w, 4), round(float(b[3]) / h, 4)] for _, b in t.path[::3]],
            })
        data = {"width": w, "height": h, "people": people,
                "events": [{**asdict(e), "time": round(e.time, 1)} for e in self.events]}
        (folder / "results.json").write_text(json.dumps(data, indent=1))


def run(source, detector, config: Config, on_frame=None) -> Result:
    """`source` yields (time, frame); `detector` maps a frame to detections."""
    tracker, events = Tracker(), []
    zones, items = ZoneMonitor(config.zones), ItemMonitor(config.alert_items)
    best: dict[int, tuple[float, np.ndarray]] = {}
    background, fewest = None, None
    for time, frame in source:
        found = detector(frame)
        people = [d for d in found if d.label == "person"]
        visible = tracker.update(people, frame, time)
        likely = [d.box for d in people if d.score >= 0.3] + [t.box for t in visible]
        new = zones.update(visible, frame.shape, time)
        new += items.update(visible, [d for d in found if d.label != "person" and d.score >= 0.4], time)
        for spot in config.watch:
            new += spot.update(frame, likely, visible, time)
        events += new

        safe = blur_heads(frame, likely)
        if fewest is None or len(likely) < fewest:
            background, fewest = safe, len(likely)
        for t in visible:
            x1, y1, x2, y2 = t.box
            overlap = max((_covered(t.box, o.box) for o in visible if o is not t), default=0)
            inside = x1 > 2 and y1 > 2 and x2 < frame.shape[1] - 2 and y2 < frame.shape[0] - 2
            quality = (1 - overlap) * (1.0 if inside else 0.3) * (y2 - y1)
            if quality > best.get(t.id, (-1,))[0]:
                best[t.id] = (quality, safe[int(y1) : int(y2) + 1, int(x1) : int(x2) + 1].copy())
        if on_frame:
            on_frame(time, safe, visible, new)
    tracks = tracker.close()
    return Result(tracks, events, {t.id: zones.route(t.id) for t in tracks},
                  {k: image for k, (_, image) in best.items()}, background)


def _covered(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / ((a[2] - a[0]) * (a[3] - a[1]) + 1e-9)
