"""两组互换，重新拟合主框融合参数和旧辅助分支。"""

from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import cv2 as cv
import numpy as np

import hotspot
from audit8 import inputs, write
from detector import Detector, SignalTracker, combine
from display_filter import confirmed
from tracker9 import Tracker9
from train_local import fit as fit_old
from train_local import samples as old_samples
from verify_photos import IDS, fit, read_pair, samples


def evaluate(folder, group):
    data = [read_pair(next(folder.glob("*_" + code + "_T.jpeg"))) for code in IDS]
    train = [p for i, p in enumerate(data) if i // 2 != group]
    weights = fit([samples(*p) for p in train])
    model = fit_old(
        [
            old_samples(
                cv.resize(f, size, interpolation=cv.INTER_AREA), cv.resize(r, size)
            )
            for f, r in train
            for size in [(640, 512), (853, 683)]
        ]
    )
    rows = []
    fusion = hotspot.fusion
    with patch.object(hotspot, "fusion", lambda f, m: fusion(f, m, weights)):
        for j, (image, raw) in enumerate(data):
            if j // 2 != group:
                continue
            for top, direction in [(0, 0), (0, 1), (0, -1), (128, 1), (128, -1)]:
                primary = Tracker9()
                old = SignalTracker(model)
                new = Detector()
                w, h = (480, 384) if direction else (640, 512)
                views = []
                for i in range(41 if direction else 1):
                    x = 4 * i if direction >= 0 else 160 - 4 * i
                    f = image[2 * top : 2 * (top + h), 2 * x : 2 * (x + w)]
                    main = primary.update(f, still=not direction)
                    old.follow(f, main, still=not direction)
                    new.follow(f, main, still=not direction)
                    views.append(
                        (x, main, combine(f, primary.extra, old.extra), new.extra)
                    )
                for i, (x, main, before, after) in enumerate(views):
                    if direction:
                        after = confirmed([v[-1] for v in views], i)
                    for k in (5, 15):
                        z = cv.blur(raw[top : top + h, x : x + w], (k, k))
                        d = k // 2
                        z[:d] = z[-d:] = -1
                        z[:, :d] = z[:, -d:] = -1

                        def hit(points):
                            m = int(28 * w / 900)
                            for u, v, _ in [main] + points:
                                u, v = round(u * w / 900), round(v * w / 900)
                                if (
                                    z[
                                        max(0, v - m) : v + m + 1,
                                        max(0, u - m) : u + m + 1,
                                    ].max()
                                    == z.max()
                                ):
                                    return 1
                            return 0

                        rows.append(
                            [
                                IDS[j],
                                top,
                                direction,
                                i,
                                k,
                                hit(before),
                                hit(after),
                                len(before),
                                len(after),
                            ]
                        )
            print(IDS[j], flush=True)
    return rows


if __name__ == "__main__":
    folder, out = inputs()
    with ProcessPoolExecutor(2) as pool:
        jobs = [pool.submit(evaluate, folder, i) for i in (0, 1)]
        rows = [row for job in jobs for row in job.result()]
    write(
        out,
        "cross.csv",
        [
            [
                "photo",
                "top",
                "direction",
                "step",
                "window",
                "before",
                "after",
                "before_count",
                "after_count",
            ]
        ]
        + rows,
    )
    for k in (5, 15):
        for still in (True, False):
            a = [r[5:] for r in rows if r[4] == k and (not r[2]) == still]
            print(k, len(a), np.sum(a, axis=0))
