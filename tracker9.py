"""V9 复用冻结主框，独立寻找最多两个局部高响应区域。"""

import cv2 as cv
import numpy as np

from hotspot import Tracker
from selection import motion


def peaks(field, main, limit):
    """640×512 上抑制重复区域，输出 900×720 坐标。"""
    z = field.copy()

    def suppress(x, y):
        z[max(0, y - 29) : y + 30, max(0, x - 29) : x + 30] = 0

    if main:
        suppress(round(main[0] * 640 / 900), round(main[1] * 640 / 900))
    result = []
    for _ in range(limit):
        _, s, _, (x, y) = cv.minMaxLoc(z)
        if s <= 0:
            break
        result.append((round(x * 900 / 640), round(y * 900 / 640), s))
        suppress(x, y)
    return result


def response(frame):
    b, g, r = cv.split(
        cv.resize(frame, (640, 512), interpolation=cv.INTER_AREA).astype("f")
    )
    color = r - cv.max(g, b)
    small = cv.blur(color, (5, 5))
    core = cv.blur(color, (9, 9))
    contrast = cv.max(
        0.25 * (core - cv.blur(color, (27, 27)))
        + 0.75 * (cv.blur(color, (13, 13)) - cv.blur(color, (39, 39)))
        + 0.35 * cv.blur(np.maximum(color, 0), (15, 15)),
        0.55 * (small - cv.blur(color, (15, 15))),
    )
    contrast[(core < 15) & (small < 30)] = 0
    contrast[:4] = contrast[-4:] = 0
    contrast[:, :4] = contrast[:, -4:] = 0
    return contrast


class Tracker9:
    version = "v9"
    score_map = staticmethod(response)
    keep_ratio = 0.48
    start_ratio = 0.72
    minimum = 25

    def __init__(self):
        self.primary = Tracker("v8")
        self.tracks = []
        self.extra = []
        self.serial = 0
        self.gray = None

    def update(self, frame, *, still=False):
        main = self.primary.update(frame)
        self.follow(frame, main, still=still)
        return main

    def tracking_image(self, frame):
        return cv.resize(frame, (640, 512), interpolation=cv.INTER_AREA)

    def follow(self, frame, main, *, still=False):
        """跟踪辅助框。主框由冻结版提供，辅助响应不反馈到主框。"""
        score = self.score_map(frame)
        peak = float(score.max())
        gray = cv.cvtColor(self.tracking_image(frame), cv.COLOR_BGR2GRAY)
        tracks = []

        def suppress(x, y):
            score[max(y - 29, 0) : y + 30, max(x - 29, 0) : x + 30] = 0

        if main:
            suppress(round(main[0] * 640 / 900), round(main[1] * 640 / 900))
        if not still:
            for u, v, age, identity in self.tracks:
                shift = motion(self.gray, gray, (u, v))
                if np.linalg.norm(shift) > 28:
                    continue
                px, py = round(u + float(shift[0])), round(v + float(shift[1]))
                if not (0 <= px < 640 and 0 <= py < 512):
                    continue
                left, top = max(0, px - 10), max(0, py - 10)
                patch = score[top : py + 11, left : px + 11]
                yy, xx = np.indices(patch.shape)
                dist = np.hypot(xx + left - px, yy + top - py)
                dx, dy = cv.minMaxLoc(patch - 0.025 * peak * dist)[3]
                if patch[dy, dx] < max(20, self.keep_ratio * peak):
                    continue
                x, y = left + dx, top + dy
                tracks.append((x, y, age + 1, identity))
                suppress(x, y)
        while len(tracks) < 2:
            _, strength, _, (x, y) = cv.minMaxLoc(score)
            if strength < max(self.minimum, self.start_ratio * peak):
                break
            self.serial += 1
            tracks.append((x, y, 1, self.serial))
            suppress(x, y)
        self.gray = gray
        self.tracks = tracks
        self.extra = [
            (round(x * 900 / 640), round(y * 900 / 640), i)
            for x, y, age, i in tracks
            if still or age >= 4
        ]
