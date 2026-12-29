"""保留主框，局部信号和伪彩色对比度共同筛选辅助框。"""

import cv2 as cv
import numpy as np

from local_signal import MODEL, response
from tracker9 import Tracker9
from tracker9 import response as contrast


class SignalTracker(Tracker9):
    version = "final"
    keep_ratio = 0.62
    start_ratio = 0.80
    minimum = 45

    def __init__(self, model=None):
        super().__init__()
        self.model = cv.ml.RTrees_load(str(MODEL)) if model is None else model

    def score_map(self, frame):
        raw = response(frame, self.model)
        base = contrast(frame)
        support = cv.dilate(base, np.ones((13, 13), np.uint8))
        score = 0.80 * raw + 0.20 * support
        score[(support < 25) | (raw < 30)] = 0
        return score


def compact(frame, point):
    # 强梯度只有一个方向时，通常是色带或长直边。只过滤辅助框。
    u, v, _ = point
    scale = frame.shape[1] / 900
    x, y, d = round(u * scale), round(v * scale), round(16 * scale)
    patch = frame[max(y - d, 0) : y + d + 1, max(x - d, 0) : x + d + 1]
    gray = cv.cvtColor(
        cv.resize(patch, (23, 23), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
    )
    gx = cv.Sobel(gray, cv.CV_32F, 1, 0)
    gy = cv.Sobel(gray, cv.CV_32F, 0, 1)
    xx, yy, xy = (
        float((gx * gx).mean()),
        float((gy * gy).mean()),
        float((gx * gy).mean()),
    )
    return xx * yy - xy * xy > 0.04 * (xx + yy) ** 2


def combine(frame, original, signals):
    return [p for p in select(original, signals) if compact(frame, p)]


def select(original, signals):
    """需有共同定位依据才改动第二个候选，分支分歧时保留原轨迹。"""
    if not original:
        return []

    def near(a, b):
        return max(abs(a[0] - b[0]), abs(a[1] - b[1])) < 42

    if not any(near(original[0], p) for p in signals):
        return original
    for x, y, identity in signals:
        if near(original[0], (x, y)):
            continue
        if len(original) > 1 and near(original[1], (x, y)):
            return original
        return [original[0], (x, y, -identity)]
    return original[:1]


class PreviousDetector(Tracker9):
    version = "final"

    def __init__(self, model=None):
        super().__init__()
        self.signal = SignalTracker(model)

    def follow(self, frame, main, *, still=False):
        super().follow(frame, main, still=still)
        self.signal.follow(frame, main, still=still)
        self.extra = combine(frame, self.extra, self.signal.extra)


class Detector(Tracker9):
    version = "final"

    def __init__(self, gpu=False):
        from display_filter import Choice

        super().__init__()
        self.choice = Choice()
        self.gpu = None
        if gpu:
            from gpu import GPU, cl

            try:
                self.gpu = GPU()
            except cl.Error as exc:
                raise RuntimeError(str(exc)) from exc
            self.primary.fuse = self.gpu.fusion
            self.score_map = self.gpu.response

    def tracking_image(self, frame):
        return self.gpu.resized if self.gpu else super().tracking_image(frame)

    def follow(self, frame, main, *, still=False):
        from display_filter import isolated, isolated_peak, wide_peak

        super().follow(frame, main, still=still)
        if self.gpu:
            _, wide, score = self.gpu.host_maps
            point = wide_peak(wide, main) or isolated_peak(score, main)
        else:
            point = isolated(frame, main)
        pts = self.choice.update(self.extra, point, still)
        self.extra = [p for p in pts if compact(frame, p)]
