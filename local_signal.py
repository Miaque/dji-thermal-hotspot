"""用局部颜色和纹理估计区域内峰值相对背景的强弱，不输出温度。"""

from pathlib import Path

import cv2 as cv
import numpy as np

MODEL = Path(__file__).parent / "models" / "local.xml.gz"
STEP = 5


def grid(a):
    return a[2::STEP, 2::STEP]


def features(image):
    b, g, r = cv.split(image.astype("f"))
    red = r - cv.max(g, b)
    strong = np.maximum(red, 0)
    fields = [r, g, b, red, strong, r - b]
    cols = []
    for size in (7, 15, 31):
        for a in fields:
            mean = grid(cv.blur(a, (size, size)))
            variance = grid(cv.blur(a * a, (size, size))) - mean * mean
            cols.extend((mean, np.sqrt(np.maximum(0, variance))))
    hot = grid(cv.dilate(cv.blur(strong, (3, 3)), np.ones((11, 11), "uint8")))
    cols.append(hot)
    return np.stack(cols, axis=-1), hot >= 25


def response(frame, model):
    x, m = features(cv.resize(frame, (640, 512), interpolation=cv.INTER_AREA))
    score = np.zeros(m.shape, "f")
    if m.any():
        score[m] = model.predict(x[m])[1][:, 0]
    field = np.zeros((512, 640), "f")
    grid(field)[:] = score
    return field
