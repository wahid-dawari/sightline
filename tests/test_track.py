import numpy as np
import pytest

from sightline.detect import Detection
from sightline.track import Tracker, iou_matrix

RED, BLUE, GREEN = (30, 30, 200), (200, 90, 30), (60, 160, 50)


def scene(people, size=(400, 800)):
    """people: list of (x, colour). Returns the frame and perfect detections."""
    frame = np.full((*size, 3), 128, np.uint8)
    found = []
    for x, color in people:
        frame[100:300, x : x + 80] = color
        found.append(Detection(np.array([x, 100, x + 80, 300], float), 0.9, "person"))
    return frame, found


def play(tracker, positions, start=0.0):
    for i, people in enumerate(positions):
        frame, found = scene(people)
        tracker.update(found, frame, start + i / 10)


def test_iou():
    a = np.array([[0, 0, 10, 10]])
    assert iou_matrix(a, np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])) == pytest.approx(
        np.array([[1, 1 / 3, 0]]))


def test_people_walking_in_parallel_keep_their_ids():
    t = Tracker()
    play(t, [[(50 + 6 * i, RED), (400 + 6 * i, BLUE)] for i in range(40)])
    assert [x.hits for x in t.close()] == [40, 40]


def test_same_person_is_relinked_after_being_hidden():
    t = Tracker()
    play(t, [[(200, RED)]] * 15 + [[]] * 30 + [[(260, RED)]] * 15)
    tracks = t.close()
    assert len(tracks) == 1 and tracks[0].start == 0


def test_different_clothes_are_not_relinked():
    t = Tracker()
    play(t, [[(200, RED)]] * 15 + [[]] * 30 + [[(260, GREEN)]] * 15)
    assert len(t.close()) == 2


def test_relink_expires_and_respects_distance():
    late, far = Tracker(), Tracker()
    play(late, [[(200, RED)]] * 15 + [[]] * 120 + [[(200, RED)]] * 15)
    play(far, [[(50, RED)]] * 15 + [[]] * 12 + [[(650, RED)]] * 15)
    assert len(late.close()) == 2 and len(far.close()) == 2


def test_flicker_is_ignored():
    t = Tracker()
    play(t, [[(200, RED)]] * 2 + [[]] * 20)
    assert t.close() == []


def test_weak_detections_keep_a_track_alive_but_do_not_start_one():
    t = Tracker()
    frame, [d] = scene([(200, RED)])
    weak = Detection(d.box, 0.2, "person")
    for i in range(20):
        t.update([d if i < 10 else weak], frame, i / 10)
    assert t.close()[0].hits == 20
    fresh = Tracker()
    for i in range(20):
        fresh.update([weak], frame, i / 10)
    assert fresh.close() == []
