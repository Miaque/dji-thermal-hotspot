from concurrent.futures import ProcessPoolExecutor

import cv2 as cv

from audit8 import ROOT, inputs, write
from detector import compact
from display_filter import Choice, confirmed, isolated
from merge_tracks import extra
from summary9 import read


def replay(folder, out, clip):
    (file,) = folder.glob(f"*_{clip}_T.mp4")
    cap = cv.VideoCapture(str(file))
    rows = read(ROOT / "artifacts/v9final" / (clip + ".csv"))
    tracks = [[]]
    choice = Choice()
    for i, r in enumerate(rows):
        ok, f = cap.read()
        if not ok or i != int(r["frame"]):
            raise ValueError(clip)
        main = int(r["x"]), int(r["y"])
        pts = choice.update(extra(r), isolated(f, main))
        tracks.append([p for p in pts if compact(f, p)])
    if cap.read()[0]:
        raise ValueError(clip)
    cap.release()
    tracks.append([])
    data = [list(rows[0])]
    for i, r in enumerate(rows):
        pts = confirmed(tracks, i + 1)
        data.append(
            [r[k] for k in ("frame", "x", "y", "event")]
            + [v for p in pts for v in p]
            + [""] * (6 - 3 * len(pts))
        )
    write(out, clip + ".csv", data)
    print(clip, flush=True)


if __name__ == "__main__":
    folder, out = inputs()
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(replay, folder, out, f"{i:04}") for i in (6, 2, 3, 8, 5, 4)]
        for job in jobs:
            job.result()
