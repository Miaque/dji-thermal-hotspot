"""使用同一张照片的真实裁剪序列隔离历史状态效应。"""

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import cv2 as cv
import numpy as np

from audit8 import inputs, write
from hotspot import Tracker
from verify_photos import IDS, read_pair


def evaluate(code, folder):
    (path,) = folder.glob(f"*_{code}_T.jpeg")
    image, raw = read_pair(path)
    assert image.shape[:2] == (1024, 1280)
    rows = []

    def run(x0, y0, w, h, direction, step, t, v7):
        f = image[2 * y0 : 2 * (y0 + h), 2 * x0 : 2 * (x0 + w)]
        r = raw[y0 : y0 + h, x0 : x0 + w]
        tracked = t.update(f)
        fresh = Tracker("v8").update(f)
        if not tracked or not fresh:
            raise ValueError(code)

        def loc(hit):
            return np.rint(np.array(hit[:2]) * w / 900).astype(int)

        a, b = loc(tracked), loc(fresh)
        previous = loc(v7.update(f))
        radius = 28 * w / 900
        for k in (5, 15):
            z = cv.blur(r, (k, k))
            m = k // 2
            z[:m] = z[-m:] = -np.inf
            z[:, :m] = z[:, -m:] = -np.inf
            peak = z.max()
            y, x = np.unravel_index(z.argmax(), z.shape)
            items = []
            for u, v in (a, b, previous):
                region = z[
                    max(0, v - int(radius)) : v + int(radius) + 1,
                    max(0, u - int(radius)) : u + int(radius) + 1,
                ]
                best = region.max()
                items.extend(
                    [
                        x0 + u,
                        y0 + v,
                        round(float(best), 3),
                        int(best == peak),
                        round(float(peak - best), 3),
                    ]
                )
            rows.append(
                [
                    code,
                    direction,
                    step,
                    x0,
                    y0,
                    w,
                    h,
                    k,
                    t.selector.event,
                    round(t.selector.ratio, 5),
                    x0 + x,
                    y0 + y,
                    round(float(peak), 3),
                    *items,
                ]
            )

    run(0, 0, 640, 512, "full", 0, Tracker("v8"), Tracker("v7"))
    for y in (0, 128):
        for direction in ("right", "left"):
            t = Tracker("v8")
            v7 = Tracker("v7")
            for i in range(41):
                run(
                    4 * i if direction == "right" else 160 - 4 * i,
                    y,
                    480,
                    384,
                    direction,
                    i,
                    t,
                    v7,
                )
    print(code, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    folder, out = inputs()
    with ProcessPoolExecutor(3) as pool:
        rows = [r for group in pool.map(evaluate, IDS, repeat(folder)) for r in group]
    write(
        out,
        "pan.csv",
        [
            [
                "photo",
                "direction",
                "step",
                "left",
                "top",
                "width",
                "height",
                "window",
                "event",
                "ratio",
                "peak_x",
                "peak_y",
                "peak",
            ]
            + [
                v + "_" + key
                for v in ("v8", "fresh", "v7")
                for key in ("x", "y", "best", "hit", "gap")
            ]
        ]
        + rows,
    )
