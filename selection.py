"""V8 在 450×360 融合分数图上跟踪主目标与挑战者。"""

import cv2 as cv
import numpy as np

GRID = np.float32([(x, y) for x in range(-10, 11, 5) for y in range(-10, 11, 5)])


def motion(last, gray, point):
    src = GRID + np.float32(point)
    dst, ok, err = cv.calcOpticalFlowPyrLK(last, gray, src, None, maxLevel=2)
    back, valid, _ = cv.calcOpticalFlowPyrLK(gray, last, dst, None, maxLevel=2)
    good = (
        (ok.ravel() > 0)
        & (valid.ravel() > 0)
        & (err.ravel() < 28)
        & (np.linalg.norm(back - src, axis=1) < 1)
    )
    if good.sum() < 8:
        return np.zeros(2)
    return np.median((dst - src)[good], axis=0)


class Selection:
    def __init__(self):
        self.gray = self.pending = None
        self.streak = self.wait = 0
        self.ratio = None
        self.event = "lost"

    def select(self, gray, scores, prev):
        last, self.gray = self.gray, gray
        _, peak, _, best = cv.minMaxLoc(scores)
        point = best
        self.event = "start"
        if prev is not None:
            shift = motion(last, gray, prev)
            px, py = prev + shift
            h, w = scores.shape
            self.event = "lost_switch"
            if 0 <= px < w and 0 <= py < h:
                # 近邻峰越接近运动预测，越优先。只选择实际有响应的像素。
                x0, y0 = max(0, int(px) - 14), max(0, int(py) - 14)
                patch = scores[y0 : int(py) + 15, x0 : int(px) + 15]
                yy, xx = np.indices(patch.shape)
                dist = np.hypot(xx + x0 - px, yy + y0 - py)
                dx, dy = cv.minMaxLoc(patch - 0.015 * peak * dist)[3]
                local = (x0 + dx, y0 + dy)
                strength = patch[dy, dx] / peak
                if np.linalg.norm(best - np.array(local)) <= 14 or strength >= 0.80:
                    point = local
                    self.event = "track"
                elif strength >= 0.45:
                    self.wait += 1
                    same = (
                        self.pending is not None
                        and np.linalg.norm(self.pending + shift - best) <= 15
                    )
                    self.streak = self.streak + 1 if same else 1
                    self.pending = np.array(best)
                    if self.streak >= 3 or self.wait >= 6:
                        self.event = "confirmed" if self.streak >= 3 else "timeout"
                    else:
                        point = local
                        self.event = "pending"
        if self.event != "pending":
            self.pending = None
            self.streak = self.wait = 0
        self.ratio = float(scores[point[1], point[0]] / peak)
        return point
