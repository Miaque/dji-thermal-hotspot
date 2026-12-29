"""独立于学习权重的小尺度响应和最终显示确认。"""

import cv2 as cv
import numpy as np

from tracker9 import peaks


def isolated(frame, main):
    b, g, r = cv.split(
        cv.resize(frame, (640, 512), interpolation=cv.INTER_AREA).astype("f")
    )
    red = np.maximum(0, r - cv.max(g, b))
    # 优先补足主框以外显著占优的大面积响应。
    wide = cv.blur(red, (19, 19))
    point = wide_peak(wide, main)
    if point is not None:
        return point
    core = cv.blur(red, (5, 5))
    if core.max() < 30:
        return None
    concentration = np.minimum(1, core / (4 + wide) / 6)
    z = g + b
    avg = cv.blur(z, (11, 11))
    std = cv.sqrt(cv.max(cv.blur(z * z, (11, 11)) - avg * avg, 0))
    texture = cv.blur(cv.absdiff(z, cv.blur(z, (3, 3))), (11, 11))
    score = std * texture / (cv.blur(g, (13, 13)) + 10) * concentration
    score[core < 30] = 0
    score[:17] = score[-17:] = 0
    score[:, :17] = score[:, -17:] = 0
    return isolated_peak(score, main)


def wide_peak(wide, main):
    if main:
        x, y = [round(v * 640 / 900) for v in main[:2]]
        primary = wide[max(0, y - 10) : y + 11, max(0, x - 10) : x + 11].max()
        _, strength, _, (u, v) = cv.minMaxLoc(wide)
        if strength > max(80, 1.1 * primary) and max(abs(x - u), abs(y - v)) >= 30:
            return round(u * 900 / 640), round(v * 900 / 640)


def isolated_peak(score, main):
    points = peaks(score, main, 2)
    if (
        not points
        or points[0][2] < 60
        or (len(points) > 1 and points[0][2] < 1.15 * points[1][2])
    ):
        return None
    return points[0][:2]


def close(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 30


class Choice:
    def __init__(self):
        self.last = None
        self.age = 0
        self.serial = 0

    def update(self, original, point, still=False):
        if point is None or self.last is None or not close(point, self.last):
            self.age = 0
            self.serial -= 1
        self.last = point
        self.age += 1
        if (
            point is None
            or (not still and self.age < 4)
            or any(close(point, p) for p in original)
        ):
            return original
        return original[:1] + [(*point, self.serial)]


def confirmed(groups, index):
    """仅保留同一轨迹连续四帧得到位置支持的部分。"""
    result = []
    for point in groups[index]:
        length = 1
        for step in (-1, 1):
            previous = point
            for delta in range(1, 4):
                j = index + step * delta
                if not 0 <= j < len(groups):
                    break
                match = next(
                    (q for q in groups[j] if q[2] == point[2] and close(q, previous)),
                    None,
                )
                if match is None:
                    break
                previous = match
                length += 1
        if length >= 4:
            result.append(point)
    return result
