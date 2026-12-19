"""Measure tracking, clothing colours and item-removal alerts on real footage.

Clips: Intel's sample-videos (CC BY 4.0). Detections are cached, because the
detector is the slow part.
"""

import json
import pickle
import time
import urllib.request
from itertools import islice
from pathlib import Path

from sightline.describe import COLORS
from sightline.detect import Detector
from sightline.events import WatchSpot
from sightline.pipeline import Config, frames, run

DATA = Path("data")
URL = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/"
FPS = {"worker-zone-detection.mp4": 5}
TABLE = (0.50, 0.17, 0.68, 0.35)  # the table top in one-by-one-person-detection.mp4


class Cached:
    """Replays saved detections, running the detector only the first time."""

    def __init__(self, clip: str):
        self.path = DATA / "cache" / f"{clip}.pkl"
        if not self.path.exists():
            detector = Detector()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            found = [detector(f) for _, f in frames(DATA / clip, FPS.get(clip, 10))]
            self.path.write_bytes(pickle.dumps(found))
        self.found = iter(pickle.loads(self.path.read_bytes()))

    def __call__(self, frame):
        return next(self.found)


def download(clip: str) -> None:
    DATA.mkdir(exist_ok=True)
    if not (DATA / clip).exists():
        urllib.request.urlretrieve(URL + clip, DATA / clip)


def people_and_colors(labels: dict) -> None:
    total = tracks = correct = 0
    for clip, people in labels.items():
        result = run(frames(DATA / clip, FPS.get(clip, 10)), Cached(clip), Config())
        by_id = {t.id: t for t in result.tracks}
        expected = {i for p in people for i in p["ids"]}
        if set(by_id) != expected:
            print(f"note: {clip} now has tracks {sorted(by_id)}, so labels.json needs checking")
        hits = 0
        for person in people:
            longest = max((by_id[i] for i in person["ids"] if i in by_id), key=lambda t: t.hits, default=None)
            for part in ("upper", "lower"):
                name = COLORS[int(getattr(longest.appearance, part).argmax())] if longest else None
                if name in person[part]:
                    hits += 1
                else:
                    print(f"  {clip} person {person['ids']}: {part} is {person[part]}, got {name}")
        print(f"{clip:<34}{len(people)} people, {len(by_id)} tracks, colours {hits}/{2 * len(people)}")
        total, tracks, correct = total + len(people), tracks + len(by_id), correct + hits
    print(f"total: {total} people, {tracks} tracks, colours {correct}/{2 * total} = {correct / 2 / total:.0%}\n")


def item_removal() -> None:
    """Draw a box on the table, then remove it during one person's visit."""
    clip = "one-by-one-person-detection.mp4"
    h, w = 432, 768

    def alerts(size, removed_at):
        def source():
            for t, frame in frames(DATA / clip, 10):
                if size and t < removed_at:
                    x, y = int(0.60 * w), int(0.24 * h)
                    frame[y - size : y, x : x + size] = (40, 70, 150)
                yield t, frame

        result = run(source(), Cached(clip), Config(watch=[WatchSpot("table", TABLE)]))
        return result, [e for e in result.events if e.kind == "item_changed"]

    result, false_alarms = alerts(0, 0)
    visits = [(t.id, (t.start + t.last_seen) / 2) for t in result.tracks]
    print(f"nothing removed: {len(false_alarms)} false alarms in {len(visits)} visits")
    for size in (10, 20, 30):
        right = sum([e.people for e in alerts(size, middle)[1]] == [(who,)] for who, middle in visits)
        print(f"{size} px item removed: right person flagged, with no other alert, in {right}/{len(visits)} visits")


def speed() -> None:
    detector = Detector()
    sample = [f for _, f in islice(frames(DATA / "store-aisle-detection.mp4", 10), 60)]
    start = time.perf_counter()
    for f in sample:
        detector(f)
    print(f"\ndetector: {len(sample) / (time.perf_counter() - start):.1f} frames/s")


if __name__ == "__main__":
    labels = json.loads(Path(__file__).with_name("labels.json").read_text())
    labels.pop("about")
    for clip in labels:
        download(clip)
    people_and_colors(labels)
    item_removal()
    speed()
