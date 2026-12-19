import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_track import BLUE, RED, scene

from sightline.detect import Detection
from sightline.events import WatchSpot, Zone
from sightline.pipeline import Config, blur_heads, frames, run
from sightline.search import search
from sightline.web import create_app

RIGHT = ((0.5, 0), (1, 0), (1, 1), (0.5, 1))


def simulate(positions, config, extra=None):
    """Run the pipeline on drawn scenes with perfect detections."""
    drawn = [scene(p) for p in positions]
    if extra:
        for i, (frame, found) in enumerate(drawn):
            extra(i, frame, found)
    queue = iter([found for _, found in drawn])
    return run(((i / 10, f) for i, (f, _) in enumerate(drawn)), lambda _: next(queue), config)


def kinds(result):
    return [(e.kind, e.people, e.zone) for e in result.events]


def test_restricted_area_and_route():
    zones = [Zone("stock room", RIGHT, restricted=True)]
    result = simulate([[(40 + 10 * i, RED)] for i in range(60)], Config(zones=zones))
    assert kinds(result) == [("restricted_area", (1,), "stock room")]
    assert [v["zone"] for v in result.routes[1]] == ["stock room"]


def test_long_stay_fires_once():
    zones = [Zone("aisle", RIGHT, max_seconds=2)]
    result = simulate([[(500, RED)]] * 60, Config(zones=zones))
    assert kinds(result) == [("long_stay", (1,), "aisle")]


def test_alert_item_is_linked_to_the_nearest_person():
    def knife(i, frame, found):
        found.append(Detection(np.array([520, 180, 540, 200], float), 0.8, "knife"))

    result = simulate([[(100, RED), (490, BLUE)]] * 20, Config(), knife)
    assert kinds(result) == [("carried_item", (2,), None)]


@pytest.mark.parametrize("removed, expected", [(True, [("item_changed", (1,), "shelf")]), (False, [])])
def test_item_removed_during_a_visit(removed, expected):
    positions = [[]] * 20 + [[(300, RED)]] * 20 + [[]] * 20

    def vase(i, frame, found):
        if not found and not (removed and i >= 40):
            frame[150:190, 320:350] = (20, 200, 220)
        frame[:] = np.clip(frame.astype(int) + (12 if i >= 40 else 0), 0, 255)  # the lights get brighter

    spot = WatchSpot("shelf", (0.3, 0.25, 0.6, 0.75))
    assert kinds(simulate(positions, Config(watch=[spot]), vase)) == expected


def test_heads_are_blurred_and_the_rest_is_untouched():
    frame = np.random.default_rng(0).integers(0, 255, (400, 400, 3), np.uint8)
    out = blur_heads(frame, [np.array([100, 100, 200, 300])])
    assert out[105:140, 110:190].std() < frame[105:140, 110:190].std() / 4
    assert (out[150:] == frame[150:]).all()


def test_save_search_and_serve(tmp_path):
    result = simulate([[(100, RED), (500, BLUE)]] * 20, Config(zones=[Zone("right", RIGHT)]))
    result.save(tmp_path)
    assert json.loads((tmp_path / "results.json").read_text())["people"][1]["route"][0]["zone"] == "right"
    assert [p["id"] for p in search(tmp_path, "blue shirt")["people"]] == [2]
    client = TestClient(create_app(tmp_path))
    assert client.get("/api/search", params={"q": "red top"}).json()["people"][0]["id"] == 1
    assert client.get("/files/people/1.jpg").status_code == 200
    assert "sightline" in client.get("/").text


def test_config_and_missing_video(tmp_path):
    path = tmp_path / "c.json"
    path.write_text('{"zones": [{"name": "a", "polygon": [[0, 0], [1, 0], [1, 1]]}], '
                    '"watch": [{"name": "b", "box": [0, 0, 1, 1]}], "alert_items": ["umbrella"]}')
    config = Config.load(path)
    assert (config.zones[0].name, config.watch[0].name, config.alert_items) == ("a", "b", {"umbrella"})
    with pytest.raises(ValueError):
        next(frames(tmp_path / "missing.mp4", 10))
