"""复跑六段原片，逐帧比对 V8 归档。"""

import csv
from concurrent.futures import ProcessPoolExecutor

import cv2 as cv

from audit8 import ROOT, inputs, write
from tracker9 import Tracker9


def run(folder, out, clip):
    cv.setNumThreads(1)
    path = ROOT / (
        "baseline/audit8/0008.csv" if clip == "0008" else "artifacts/V678.csv"
    )
    with path.open(encoding="utf-8-sig") as f:
        ref = [r for r in csv.DictReader(f) if r.get("片段", clip) == clip]
    (src,) = folder.glob(f"*_{clip}_T.mp4")
    cap = cv.VideoCapture(str(src))
    t = Tracker9()
    rows = [["frame", "x", "y", "event", "x1", "y1", "id1", "x2", "y2", "id2"]]
    try:
        if cap.get(5) != 30 or cap.get(7) != len(ref):
            raise ValueError(clip)
        for i, r in enumerate(ref):
            ok, f = cap.read()
            if not ok:
                raise RuntimeError(i)
            hit = t.update(f)
            expected = (
                (int(r["v8_x"]), int(r["v8_y"]))
                if clip == "0008"
                else (int(r["V8中心X"]), int(r["V8中心Y"]))
            )
            if (
                not hit
                or hit[:2] != expected
                or t.primary.selector.event != r.get("event", r.get("V8状态"))
            ):
                raise ValueError((clip, i, expected, hit))
            rows.append(
                [
                    i,
                    *expected,
                    t.primary.selector.event,
                    *[x for p in t.extra for x in p],
                    *([""] * (6 - 3 * len(t.extra))),
                ]
            )
        if cap.read()[0]:
            raise ValueError(clip)
    finally:
        cap.release()
    write(out, clip + ".csv", rows)
    print(clip, len(rows) - 1, flush=True)


if __name__ == "__main__":
    folder, out = inputs()
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(run, folder, out, f"{n:04}") for n in (6, 2, 3, 8, 5, 4)]
        for job in jobs:
            job.result()
