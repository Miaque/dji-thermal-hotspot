import cv2 as cv
import numpy as np

from audit8 import ROOT, inputs, write
from detector import compact
from display_filter import Choice, confirmed, isolated
from summary9 import read
from verify_photos import IDS, read_pair


def validate(folder, out):
    base = read(ROOT / "baseline/audit8/pan.csv")
    old = read(ROOT / "artifacts/v9final/photos.csv")
    previous = read(ROOT / "artifacts/release/check.csv")
    results = [
        [
            "photo",
            "direction",
            "top",
            "step",
            "window",
            "previous",
            "previous_held",
            "new",
            "new_gap",
            "count",
            "weak",
        ]
    ]
    for code in IDS:
        img, raw = read_pair(next(folder.glob("*_" + code + "_T.jpeg")))
        views = []
        for j in range(0, len(base), 2):
            r = base[j]
            if r["photo"] != code:
                continue
            x, y, w, h, i = [
                int(r[k]) for k in ("left", "top", "width", "height", "step")
            ]
            if not i:
                choice = Choice()
            frame = img[2 * y : 2 * (y + h), 2 * x : 2 * (x + w)]

            def project(u, v):
                return (round((int(u) - x) * 900 / w), round((int(v) - y) * 900 / w))

            main = project(r["v8_x"], r["v8_y"])
            orig = [
                (*project(old[j]["x" + k], old[j]["y" + k]), int(k))
                for k in ("1", "2")
                if old[j]["x" + k]
            ]
            pts = choice.update(orig, isolated(frame, main), w == 640)
            views.append(
                (j, x, y, w, h, i, main, [p for p in pts if compact(frame, p)])
            )
        for q, (j, x, y, w, h, i, main, pts) in enumerate(views):
            if w != 640:
                pts = confirmed([v[-1] for v in views[q - i : q - i + 41]], i)
            for offset, k in enumerate((5, 15)):
                z = cv.blur(raw[y : y + h, x : x + w], (k, k))
                d = k // 2
                cutoff = np.percentile(z[d:-d, d:-d], 99)
                z[:d] = z[-d:] = -1
                z[:, :d] = z[:, -d:] = -1
                m = int(28 * w / 900)
                vals = []
                for u, v, *_ in [main] + pts:
                    u, v = round(u * w / 900), round(v * w / 900)
                    vals.append(
                        z[max(0, v - m) : v + m + 1, max(0, u - m) : u + m + 1].max()
                    )
                a, b = previous[3 * (j + offset) + 1 : 3 * (j + offset) + 3]
                assert (
                    a["photo"] == code
                    and a["variant"] == "final"
                    and b["variant"] == "held"
                )
                results.append(
                    [
                        code,
                        a["direction"],
                        y,
                        i,
                        k,
                        a["hit"],
                        b["hit"],
                        int(max(vals) == z.max()),
                        round(float(z.max() - max(vals)), 3),
                        len(pts),
                        sum(v < cutoff for v in vals[1:]),
                    ]
                )
    write(out, "coverage.csv", results)
    for k in (5, 15):
        for n in (*IDS, "all"):
            a = np.array(
                [
                    [int(v) for v in r[5:8]]
                    for r in results[1:]
                    if r[4] == k and r[1] != "full" and (n == "all" or r[0] == n)
                ]
            )
            print(k, n, a.sum(0))
    print([r[:8] for r in results[1:] if r[1] == "full"])


if __name__ == "__main__":
    validate(*inputs())
