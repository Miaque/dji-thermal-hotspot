"""V6 稳定性基线和 V7 双路定位、V8 多热点跟踪。每段视频使用一个独立的跟踪器。"""

from functools import lru_cache
from pathlib import Path
import cv2 as cv
import numpy as np
from selection import Selection

MODEL_DIR = Path(__file__).parent / "models"
with np.load(MODEL_DIR / "weights6.npz") as data:
    w4, w5, center, scale, library = [
        data[k] for k in ("w4", "w5", "center", "scale", "library")
    ]

dual = np.load(MODEL_DIR / "dual7.npy").astype("f")


def fusion(f, m, weights=dual):
    b, g, r = cv.split(
        cv.resize(f, (640, 512), interpolation=cv.INTER_AREA).astype("f") / 255
    )
    z = cv.merge([r, g, b, r * r, g * g, b * b, r * g, g * b, r * b])
    scores = np.zeros((512, 640, 2), np.float32)
    for i, size in enumerate((5, 15, 31)):
        scores += cv.blur(z @ weights[1 + i * 9 : 10 + i * 9], (size, size))
    scores += weights[0]
    scores = cv.resize(scores, (450, 360))
    signal = np.maximum(scores, 0) / np.maximum(scores.max((0, 1)), 1)
    return m.astype("f") / float(m.max()) + 0.5 * signal.mean(2)


@lru_cache(maxsize=5)
def ring(lo, hi):
    # 半像素中心的方环，靠近图像边缘时只裁剪模板，保持采样顺序。
    mask = np.ones((2 * hi, 2 * hi), dtype=bool)
    mask[hi - lo : hi + lo, hi - lo : hi + lo] = False
    return mask


def measure(b, g, r, red, x, y):
    values = []
    absolute = []
    for lo, hi in ((0, 5), (5, 16), (16, 40), (40, 80), (80, 135)):
        left, t = max(0, x - hi), max(0, y - hi)
        right, bottom = min(x + hi, r.shape[1]), min(y + hi, r.shape[0])
        mask = ring(lo, hi)[t - y + hi : bottom - y + hi, left - x + hi : right - x + hi]
        R, G, B, D = [
            ch[t:bottom, left:right][mask].astype(np.float32) for ch in (r, g, b, red)
        ]
        lum = 0.299 * R + 0.587 * G + 0.114 * B
        d_mean, lum_mean = D.mean(), lum.mean()
        d_std, lum_std = D.std(mean=d_mean), lum.std(mean=lum_mean)
        if hi <= 80:
            absolute.extend([d_mean, d_std, lum_std, R.std(), B.std()])
        values.extend([d_mean, d_std, lum_mean, lum_std])
        for channel in (R - G, R - B):
            mean = channel.mean()
            values.extend([mean, channel.std(mean=mean)])
    # 保留核心特征，外围各环取相对核心的差值。
    values = np.array(values, dtype=float).reshape(5, 8)
    values[1:] -= values[0]
    values = values.ravel()
    return np.r_[absolute, values]


class Tracker:
    fuse = staticmethod(fusion)

    def __init__(self, version="v6"):
        if version not in ("v6", "v7", "v8"):
            raise ValueError(version)
        self.version = version
        self.selector = Selection() if version == "v8" else None
        self.prev = None
        self.state = None

    def update(self, f: np.ndarray) -> tuple[int, int, float] | None:
        """接收 5:4 BGR 帧，返回 900×720 坐标和估算标签。未检出时返回 None。"""
        b, g, r = cv.split(cv.resize(f, (450, 360), interpolation=cv.INTER_AREA))
        red = cv.subtract(r, cv.max(g, b))
        self.planes = b, g, r, red
        m = cv.boxFilter(
            red, cv.CV_16U, (10, 10), normalize=False, borderType=cv.BORDER_CONSTANT
        )
        _, peak, _, (x, y) = cv.minMaxLoc(m)
        if peak < 1500:
            if self.selector:
                self.state = None
                self.selector = Selection()
            self.prev = None
            return None
        if self.version in ("v7", "v8"):
            m = self.fuse(f, m)
            _, peak, _, (x, y) = cv.minMaxLoc(m)
        if self.selector:
            x, y = self.selector.select(
                cv.cvtColor(cv.merge((b, g, r)), cv.COLOR_BGR2GRAY), m, self.prev
            )
            if self.selector.event in ("confirmed", "lost_switch", "timeout"):
                self.state = None
        elif self.prev:
            u, v = self.prev
            left, top = max(0, u - 16), max(0, v - 16)
            _, near, _, (p, q) = cv.minMaxLoc(m[top : v + 17, left : u + 17])
            if near * 1.3 >= peak:
                x, y = left + p, top + q
        self.prev = (x, y)
        # V6/V7 沿用冻结版的状态规则。切换目标或短时丢失后仍保留温度特征。
        raw = measure(b, g, r, red, x, y)
        self.state = raw if self.state is None else 0.85 * self.state + 0.15 * raw
        state = self.state
        z = (state[:20] - center) / scale
        distances = np.mean((library - z) ** 2, axis=1)
        alpha = np.exp(-np.partition(distances, 9)[:10].mean())
        v4 = w4[0] + w4[1:] @ state[:20]
        v5 = w5[0] + w5[1:] @ state[20:]
        pred = alpha * v4 + (1 - alpha) * v5
        return 2 * x, 2 * y, float(pred)
