"""冻结主框来自已逐帧核验的原版表。重新解码六段原片，验证辅助框。"""

from concurrent.futures import ProcessPoolExecutor

import cv2 as cv

from audit8 import ROOT, inputs, write
from detector import SignalTracker
from summary9 import read


def replay(folder, out, clip):
    rows = read(ROOT / "artifacts/v9final" / (clip + ".csv"))
    (path,) = folder.glob(f"*_{clip}_T.mp4")
    cap = cv.VideoCapture(str(path))
    t = SignalTracker()
    result = [list(rows[0])]
    try:
        for i, r in enumerate(rows):
            ok, f = cap.read()
            if not ok or int(r["frame"]) != i:
                raise ValueError(i)
            t.follow(f, (int(r["x"]), int(r["y"])))
            result.append(
                [
                    i,
                    r["x"],
                    r["y"],
                    r["event"],
                    *[q for p in t.extra for q in p],
                    *([""] * (6 - 3 * len(t.extra))),
                ]
            )
        if cap.read()[0]:
            raise ValueError(clip)
    finally:
        cap.release()
    write(out, clip + ".csv", result)
    print(clip, flush=True)


if __name__ == "__main__":
    folder, out = inputs()
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(replay, folder, out, f"{i:04}") for i in (6, 2, 3, 8, 5, 4)]
        for job in jobs:
            job.result()
