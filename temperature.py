"""在原始帧上复用冻结的温度回归模型，每个可见目标独立平滑。"""

from concurrent.futures import ProcessPoolExecutor

import cv2 as cv
import numpy as np

from audit8 import ROOT, inputs, write
from hotspot import center, library, measure, scale, w4, w5
from merge_tracks import extra
from summary9 import read


def predict(state):
    z = (state[:20] - center) / scale
    distances = np.mean((library - z) ** 2, axis=1)
    alpha = np.exp(-np.partition(distances, 9)[:10].mean())
    return float(
        alpha * (w4[0] + w4[1:] @ state[:20])
        + (1 - alpha) * (w5[0] + w5[1:] @ state[20:])
    )


def channels(frame):
    b, g, r = cv.split(cv.resize(frame, (450, 360), interpolation=cv.INTER_AREA))
    return b, g, r, cv.subtract(r, cv.max(g, b))


class Estimates:
    def __init__(self):
        self.history = {}

    def update(self, planes, points, cache):
        current = {}
        values = []
        for x, y, key in points:
            pos = round(x / 2), round(y / 2)
            if pos not in cache:
                cache[pos] = measure(*planes, *pos)
            state = cache[pos]
            if key in self.history:
                state = 0.85 * self.history[key] + 0.15 * state
            current[key] = state
            values.append(predict(state))
        self.history = current
        return values


def process(folder, out, clip):
    (path,) = folder.glob(f"*_{clip}_T.mp4")
    cap = cv.VideoCapture(str(path))
    tables = [
        read(ROOT / "artifacts" / name / (clip + ".csv"))
        for name in ("release", "stable")
    ]
    main, left, right = Estimates(), Estimates(), Estimates()
    rows = [["frame", "primary", "left1", "left2", "right1", "right2"]]
    try:
        for i, (a, b) in enumerate(zip(*tables, strict=True)):
            ok, f = cap.read()
            if (
                not ok
                or any(a[k] != b[k] for k in ("frame", "x", "y", "event"))
                or int(a["frame"]) != i
            ):
                raise ValueError((clip, i))
            planes = channels(f)
            cache = {}
            if a["event"] not in ("track", "pending"):
                main.history.clear()
            values = main.update(planes, [(int(a["x"]), int(a["y"]), 0)], cache)
            for t, r in [(left, a), (right, b)]:
                vals = t.update(planes, extra(r), cache)
                values.extend(vals + [""] * (2 - len(vals)))
            rows.append([i, *values])
        if cap.read()[0]:
            raise ValueError(clip)
    finally:
        cap.release()
    write(out, clip + ".csv", rows)
    print(clip, len(rows) - 1, flush=True)


if __name__ == "__main__":
    folder, out = inputs()
    with ProcessPoolExecutor(3) as pool:
        jobs = [
            pool.submit(process, folder, out, f"{n:04}") for n in (6, 2, 3, 8, 5, 4)
        ]
        for job in jobs:
            job.result()
