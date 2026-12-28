"""将逐帧验证过的原辅助轨迹和独立信号轨迹按线上相同规则组合。"""

import sys
from pathlib import Path

import cv2 as cv

from audit8 import ROOT, write
from detector import combine
from summary9 import read


def extra(r):
    return [
        (int(r["x" + k]), int(r["y" + k]), int(r["id" + k]))
        for k in ("1", "2")
        if r["x" + k]
    ]


def merge(folder, signals, out):
    out.mkdir(exist_ok=True, parents=True)
    for file in sorted(signals.glob("000?.csv")):
        old = read(ROOT / "artifacts/v9final" / file.name)
        rows = [list(old[0])]
        (video,) = folder.glob(f"*_{file.stem}_T.mp4")
        cap = cv.VideoCapture(str(video))
        for a, b in zip(old, read(file), strict=True):
            keys = ("frame", "x", "y", "event")
            if any(a[k] != b[k] for k in keys):
                raise ValueError(file)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(file)
            pts = combine(frame, extra(a), extra(b))
            rows.append(
                [
                    *[a[k] for k in keys],
                    *[v for point in pts for v in point],
                    *([""] * (6 - 3 * len(pts))),
                ]
            )
        cap.release()
        write(out, file.name, rows)


if __name__ == "__main__":
    merge(*map(Path, sys.argv[1:]))
