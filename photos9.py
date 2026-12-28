"""与 V8 同样的整图、双向平移和原始信号窗口。"""

import csv

import cv2 as cv
import numpy as np

from audit8 import ROOT, inputs, write
from hotspot import fusion
from tracker9 import Tracker9, peaks
from verify_photos import IDS, read_pair


def control(f, main, n):
    if not n:
        return []
    b, g, r = cv.split(cv.resize(f, (450, 360), interpolation=cv.INTER_AREA))
    m = cv.boxFilter(
        cv.subtract(r, cv.max(b, g)),
        cv.CV_16U,
        (10, 10),
        normalize=False,
        borderType=cv.BORDER_CONSTANT,
    )
    scores = cv.resize(fusion(f, m), (640, 512))
    return peaks(scores, main, n)


def evaluate(folder, out):
    with (ROOT / "baseline/audit8/pan.csv").open(encoding="utf-8-sig") as stream:
        base = list(csv.DictReader(stream))
    rows = [
        [
            "photo",
            "direction",
            "top",
            "step",
            "window",
            "extra",
            "v8_hit",
            "control_hit",
            "v9_hit",
            "v8_gap",
            "control_gap",
            "v9_gap",
            "x1",
            "y1",
            "x2",
            "y2",
        ]
    ]
    for code in IDS:
        (p,) = folder.glob(f"*_{code}_T.jpeg")
        image, raw = read_pair(p)
        sub = [r for r in base if r["photo"] == code]
        for r, s in zip(sub[::2], sub[1::2]):
            x, y, w, h, i = [
                int(r[key]) for key in ("left", "top", "width", "height", "step")
            ]
            if i == 0:
                t = Tracker9()
            f = image[2 * y : 2 * (y + h), 2 * x : 2 * (x + w)]
            main = t.update(f, still=r["direction"] == "full")
            radius = int(28 * w / 900)

            def point(hit):
                return tuple(np.rint(np.array(hit[:2]) * w / 900).astype(int))

            primary = point(main)
            extra = list(map(point, t.extra))
            alt = list(map(point, control(f, main, len(extra))))
            if len(alt) != len(extra):
                raise ValueError("候选数不同")
            for item in (r, s):
                k = int(item["window"])
                z = cv.blur(raw[y : y + h, x : x + w], (k, k))
                d = k // 2
                z[:d] = z[-d:] = -np.inf
                z[:, :d] = z[:, -d:] = -np.inf
                best = z.max()

                def gap(points):
                    return round(
                        float(
                            best
                            - max(
                                z[
                                    max(0, v - radius) : v + radius + 1,
                                    max(0, u - radius) : u + radius + 1,
                                ].max()
                                for u, v in points
                            )
                        ),
                        3,
                    )

                gaps = [gap([primary] + points) for points in ([], alt, extra)]
                if gaps[0] != float(item["v8_gap"]) or (
                    primary[0] + x,
                    primary[1] + y,
                ) != (int(item["v8_x"]), int(item["v8_y"])):
                    raise ValueError((code, i))
                rows.append(
                    [
                        code,
                        r["direction"],
                        y,
                        i,
                        k,
                        len(extra),
                        *[int(g == 0) for g in gaps],
                        *gaps,
                        *[q for u, v in extra for q in (u + x, v + y)],
                        *([""] * (4 - 2 * len(extra))),
                    ]
                )
        print(code, flush=True)
    write(out, "photos.csv", rows)


if __name__ == "__main__":
    evaluate(*inputs())
