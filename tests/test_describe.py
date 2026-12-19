import numpy as np
import pytest

from sightline.describe import COLORS, Appearance, match, name_colors, parse_query


@pytest.mark.parametrize("bgr, name", [
    ((20, 20, 20), "black"), ((120, 120, 120), "gray"), ((240, 240, 240), "white"), ((30, 30, 200), "red"),
    ((20, 120, 250), "orange"), ((30, 60, 110), "brown"), ((40, 220, 240), "yellow"), ((60, 160, 50), "green"),
    ((150, 150, 30), "teal"), ((180, 90, 30), "blue"), ((30, 90, 100), "green"),
])
def test_color_names(bgr, name):
    assert COLORS[name_colors(np.full((2, 2, 3), bgr, np.uint8))[0, 0]] == name


def dressed(upper, lower):
    frame = np.full((200, 100, 3), 255, np.uint8)
    frame[40:100, 20:80], frame[100:180, 20:80] = upper, lower
    a = Appearance()
    a.add(frame, np.array([0, 0, 100, 200]))
    return a


def test_appearance_reads_torso_and_legs():
    a = dressed((30, 30, 200), (20, 20, 20))
    assert COLORS[a.upper.argmax()] == "red" and COLORS[a.lower.argmax()] == "black"
    assert a.similarity(a) == pytest.approx(1)
    assert a.similarity(dressed((180, 90, 30), (240, 240, 240))) < 0.1


def test_parse_query():
    q = parse_query("person in a teal shirt and black pants with a backpack")
    assert (q.upper, q.lower, q.items, q.ignored) == (("teal",), ("black",), ("backpack",), ())
    assert parse_query("someone in red").upper == ("red",)
    assert parse_query("black bag").upper == ()


def test_words_about_who_someone_is_are_reported_not_used():
    q = parse_query("tall young man in a blue jacket")
    assert q.upper == ("blue",) and q.ignored == ("tall", "young", "man")


def test_match_needs_every_part():
    upper, lower = {"red": 0.9}, {"black": 0.8}
    assert match(parse_query("red shirt black pants"), upper, lower, {}) > 0.8
    assert match(parse_query("red shirt and white pants"), upper, lower, {}) == 0
    assert match(parse_query("red shirt with a backpack"), upper, lower, {}) == 0
    assert match(parse_query("hello"), upper, lower, {}) == 0
