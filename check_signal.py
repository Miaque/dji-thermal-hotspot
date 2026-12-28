import cv2 as cv
import numpy as np

from audit8 import ROOT, inputs, write
from detector import SignalTracker, combine
from summary9 import read
from train_local import fit, samples
from verify_photos import IDS, read_pair


def check(folder, out):
    base = read(ROOT / "baseline/audit8/pan.csv")
    old = read(ROOT / "artifacts/v9final/photos.csv")
    data = [read_pair(next(folder.glob("*_" + n + "_T.jpeg"))) for n in IDS]
    rows = [
        [
            "photo",
            "direction",
            "top",
            "step",
            "window",
            "variant",
            "boxes",
            "hit",
            "gap",
            "below_top_1pct",
            "best",
            "cutoff",
        ]
    ]
    for j, code in enumerate(IDS):
        image, raw = data[j]
        model = fit(
            [
                samples(
                    cv.resize(f, size, interpolation=cv.INTER_AREA), cv.resize(r, size)
                )
                for i, (f, r) in enumerate(data)
                if i // 2 != j // 2
                for size in [(640, 512), (853, 683)]
            ]
        )
        for idx in range(0, len(base), 2):
            r = base[idx]
            if r["photo"] != code:
                continue
            x, y, w, h, i = [
                int(r[key]) for key in ("left", "top", "width", "height", "step")
            ]
            if i == 0:
                t = SignalTracker()
                held = SignalTracker(model)
            f = image[2 * y : 2 * (y + h), 2 * x : 2 * (x + w)]
            primary = int(r["v8_x"]) - x, int(r["v8_y"]) - y
            fields = {
                "old": [
                    (int(old[idx]["x" + k]) - x, int(old[idx]["y" + k]) - y)
                    for k in ("1", "2")
                    if old[idx]["x" + k]
                ]
            }
            for name, tracker in (("final", t), ("held", held)):
                tracker.follow(f, tuple(a * 900 / w for a in primary), still=w == 640)
                fields[name] = [
                    (round(u * w / 900), round(v * w / 900))
                    for u, v, _ in combine(
                        f,
                        [
                            (round(a * 900 / w), round(b * 900 / w), 0)
                            for a, b in fields["old"]
                        ],
                        tracker.extra,
                    )
                ]
            m = int(w * 28 / 900)
            for k in (5, 15):
                z = cv.blur(raw[y : y + h, x : x + w], (k, k))
                d = k // 2
                inner = z[d:-d, d:-d]
                cutoff = np.percentile(inner, 99)
                z[:d] = z[-d:] = -1
                z[:, :d] = z[:, -d:] = -1

                def best(u, v):
                    return z[max(0, v - m) : v + m + 1, max(0, u - m) : u + m + 1].max()

                for name, pts in fields.items():
                    vals = [best(*p) for p in pts]
                    top = max([best(*primary)] + vals)
                    rows.append(
                        [
                            code,
                            r["direction"],
                            y,
                            i,
                            k,
                            name,
                            len(vals),
                            int(top == z.max()),
                            round(float(z.max() - top), 3),
                            sum(v < cutoff for v in vals),
                            top,
                            cutoff,
                        ]
                    )
        write(out, "check.csv", rows)
        print(code, flush=True)


if __name__ == "__main__":
    check(*inputs())
