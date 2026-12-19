"""Object detection with YOLOX-s (Apache 2.0), run on the CPU with ONNX Runtime."""

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "yolox_s.onnx"
SIZE = 640

# The COCO classes used here. The model knows 80; the rest are ignored.
CLASSES = {
    0: "person", 24: "backpack", 25: "umbrella", 26: "handbag", 28: "suitcase",
    34: "baseball bat", 43: "knife", 76: "scissors",
}


@dataclass(frozen=True)
class Detection:
    box: np.ndarray  # x1, y1, x2, y2 in pixels
    score: float
    label: str


def _grid():
    cells, strides = [], []
    for stride in (8, 16, 32):
        n = SIZE // stride
        ys, xs = np.mgrid[:n, :n]
        cells.append(np.stack([xs, ys], -1).reshape(-1, 2))
        strides.append(np.full((n * n, 1), stride))
    return np.concatenate(cells), np.concatenate(strides)


class Detector:
    def __init__(self, model: str | Path = DEFAULT_MODEL, min_score: float = 0.1):
        model = Path(model)
        if not model.exists():
            model.parent.mkdir(parents=True, exist_ok=True)
            partial = model.with_suffix(".part")
            urllib.request.urlretrieve(URL, partial)
            partial.rename(model)
        options = ort.SessionOptions()
        options.intra_op_num_threads = os.cpu_count() or 1
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.min_score = min_score
        self.cells, self.strides = _grid()

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        ratio = min(SIZE / h, SIZE / w)
        canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
        resized = cv2.resize(frame, (int(w * ratio), int(h * ratio)))
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        image = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.session.run(None, {"images": image})[0][0]

        ids = np.array(list(CLASSES))
        scores = out[:, 4:5] * out[:, 5 + ids]
        best = scores.argmax(1)
        score = scores[np.arange(len(scores)), best]
        keep = score >= self.min_score
        center = (out[keep, :2] + self.cells[keep]) * self.strides[keep]
        size = np.exp(out[keep, 2:4]) * self.strides[keep]
        boxes = np.hstack([center - size / 2, center + size / 2]) / ratio
        boxes = boxes.clip(0, [w, h, w, h])
        best, score = best[keep], score[keep]

        found = []
        for c in np.unique(best):
            rows = np.flatnonzero(best == c)
            xywh = np.hstack([boxes[rows, :2], boxes[rows, 2:] - boxes[rows, :2]])
            for i in cv2.dnn.NMSBoxes(xywh.tolist(), score[rows].tolist(), self.min_score, 0.6):
                r = rows[i]
                found.append(Detection(boxes[r], float(score[r]), CLASSES[ids[c]]))
        return found
