"""复跑 V8 并合并冻结的 V6/V7 逐帧结果。"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2 as cv
import numpy as np
from hotspot import Tracker
from verify import BASELINE


def residual(last, gray, prev, point):
    grid = np.float32([(i, j) for i in range(-18, 19, 9) for j in range(-18, 19, 9)])
    origin = grid + np.float32(prev)
    dest, status, e = cv.calcOpticalFlowPyrLK(
        last, gray, origin, None, winSize=(21, 21), maxLevel=3
    )
    back, st, _ = cv.calcOpticalFlowPyrLK(
        gray, last, dest, None, winSize=(21, 21), maxLevel=3
    )
    mask = (
        (status.ravel() > 0)
        & (st.ravel() > 0)
        & (np.linalg.norm(back - origin, axis=1) < 1.5)
        & (e.ravel() < 28)
    )
    if mask.sum() < 8:
        return ""
    move = np.median((dest - origin)[mask], axis=0)
    return round(float(np.linalg.norm(np.subtract(point, prev) - move)), 3)


def run(folder, clip):
    cv.setNumThreads(1)
    with BASELINE.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["片段"] == clip]
    (path,) = folder.glob(f"*_{clip}_T.mp4")
    cap = cv.VideoCapture(str(path))
    tracker = Tracker("v8")
    last = prev = None
    try:
        for i, row in enumerate(rows):
            ok, f = cap.read()
            if not ok or int(float(row["帧号从0起"])) != i:
                raise RuntimeError((clip, i))
            gray = cv.cvtColor(
                cv.resize(f, (900, 720), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
            )
            hit = tracker.update(f)
            if hit is None:
                raise RuntimeError(f"{clip} frame {i} missed")
            x, y, t = hit
            row.update(
                V8中心X=x,
                V8中心Y=y,
                V8估算值非实测=round(t, 3),
                V8帧间移动px=round(float(np.linalg.norm(np.subtract((x, y), prev))), 3)
                if prev
                else "",
                V8校正后移动px=residual(last, gray, prev, (x, y)) if prev else "",
                V8状态=tracker.selector.event,
                V8相对峰值=round(tracker.selector.ratio, 6),
            )
            last, prev = gray, (x, y)
        if not rows or cap.read()[0]:
            raise RuntimeError(clip)
    finally:
        cap.release()
    print(clip, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(run, args.folder, f"{n:04d}") for n in (6, 2, 3, 5, 4)]
        rows = sorted(
            [r for job in jobs for r in job.result()], key=lambda r: r["片段"]
        )
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
