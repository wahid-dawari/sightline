"""Describe people by clothing colour and carried items, and search by that description.

Faces are never used: colours come only from the torso and legs.
"""

import re
from dataclasses import dataclass, field

import cv2
import numpy as np

COLORS = ("black", "gray", "white", "red", "orange", "brown", "yellow", "green", "teal", "blue", "purple", "pink")
_INDEX = {c: i for i, c in enumerate(COLORS)}

# Parts of the person box, as fractions: top, bottom, left, right.
# The head is the part above the torso, which is also what gets blurred.
TORSO = (0.20, 0.45, 0.28, 0.72)
LEGS = (0.55, 0.85, 0.30, 0.70)


def name_colors(bgr: np.ndarray) -> np.ndarray:
    """Map every pixel to an index into COLORS."""
    h, s, v = (c.astype(int) for c in cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)))
    out = np.select(
        [h < 7, h < 20, h < 33, h < 78, h < 97, h < 128, h < 150, h < 172],
        [_INDEX[c] for c in ("red", "orange", "yellow", "green", "teal", "blue", "purple", "pink")],
        _INDEX["red"],
    )
    out[(h >= 4) & (h < 19) & (v < 165)] = _INDEX["brown"]
    out[(h >= 19) & (h < 33) & (v < 165)] = _INDEX["green"]  # olive
    faint = s < 50
    out[faint & (v >= 170)] = _INDEX["white"]
    out[faint & (v < 170)] = _INDEX["gray"]
    out[(v < 50) | ((v < 75) & (s < 110))] = _INDEX["black"]
    return out


def region_histogram(frame: np.ndarray, box, region) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    top, bottom, left, right = region
    w, h = x2 - x1, y2 - y1
    rows = slice(int(y1 + top * h), int(y1 + bottom * h))
    cols = slice(int(x1 + left * w), int(x1 + right * w))
    patch = frame[rows, cols]
    if patch.size < 3 * 30:
        return None
    return np.bincount(name_colors(patch).ravel(), minlength=len(COLORS)) / (patch.size / 3)


@dataclass
class Appearance:
    """Average colours over a track, so one bad frame matters little."""

    upper: np.ndarray = field(default_factory=lambda: np.zeros(len(COLORS)))
    lower: np.ndarray = field(default_factory=lambda: np.zeros(len(COLORS)))
    samples: int = 0

    def add(self, frame: np.ndarray, box) -> None:
        upper, lower = region_histogram(frame, box, TORSO), region_histogram(frame, box, LEGS)
        if upper is None or lower is None:
            return
        self.samples += 1
        self.upper += (upper - self.upper) / self.samples
        self.lower += (lower - self.lower) / self.samples

    def merge(self, other: "Appearance") -> None:
        total = self.samples + other.samples
        if total:
            self.upper = (self.upper * self.samples + other.upper * other.samples) / total
            self.lower = (self.lower * self.samples + other.lower * other.samples) / total
            self.samples = total

    def similarity(self, other: "Appearance") -> float:
        """Bhattacharyya coefficient: 1 means identical colour mixes."""
        return float((np.sqrt(self.upper * other.upper).sum() + np.sqrt(self.lower * other.lower).sum()) / 2)


_WORDS = {c: (c,) for c in COLORS} | {
    "green": ("green", "teal"), "grey": ("gray",), "turquoise": ("teal",), "navy": ("blue",),
    "tan": ("brown",), "olive": ("green",), "dark": ("black",), "khaki": ("brown", "yellow"),
}
_UPPER = set("shirt top jacket coat hoodie sweater vest blouse tshirt".split())
_LOWER = set("pants trousers jeans shorts skirt leggings bottoms".split())
_ITEMS = {
    "backpack": "backpack", "rucksack": "backpack", "bag": "handbag", "handbag": "handbag", "purse": "handbag",
    "suitcase": "suitcase", "luggage": "suitcase", "umbrella": "umbrella", "bat": "baseball bat",
    "knife": "knife", "scissors": "scissors",
}
_FILLER = set("a an the in with and wearing carrying holding person someone people who is has baseball t".split())


@dataclass(frozen=True)
class Query:
    upper: tuple[str, ...] = ()
    lower: tuple[str, ...] = ()
    items: tuple[str, ...] = ()
    ignored: tuple[str, ...] = ()


def parse_query(text: str) -> Query:
    """Read e.g. "green top and black pants with a backpack".

    Words it has no support for, including any about who someone is, are
    returned in `ignored` so the caller can tell the user.
    """
    upper, lower, items, ignored, pending = (), (), [], [], ()
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in _WORDS:
            pending = _WORDS[word]
        elif word in _UPPER or word in _LOWER:
            if not pending:
                ignored.append(word)
            elif word in _UPPER:
                upper = pending
            else:
                lower = pending
            pending = ()
        elif word in _ITEMS:
            items.append(_ITEMS[word])
            pending = ()
        elif word not in _FILLER:
            ignored.append(word)
    if pending and not upper:  # "person in green"
        upper = pending
    return Query(upper, lower, tuple(items), tuple(ignored))


def match(query: Query, upper: dict, lower: dict, items: dict) -> float:
    """Score from 0 to 1. Every part of the description has to fit."""
    parts = []
    for wanted, seen in ((query.upper, upper), (query.lower, lower)):
        if wanted:
            parts.append(sum(seen.get(c, 0) for c in wanted))
    parts += [1.0 if item in items else 0.0 for item in query.items]
    return float(np.prod(parts) ** (1 / len(parts))) if parts else 0.0
