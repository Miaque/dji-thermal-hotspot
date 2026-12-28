"""V8 冻结验证。只读取原片和权重，不导出估温。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from hotspot import Tracker
from verify_photos import IDS

ROOT = Path(__file__).resolve().parent

cv.setNumThreads(1)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frozen = json.loads((ROOT / "baseline/v8-lock.json").read_text())
    for n, h in frozen.items():
        if digest(ROOT / n) != h:
            raise ValueError(n)
    args.output.mkdir(exist_ok=True, parents=True)
    return args.folder, args.output


def write(out, name, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerows(rows)


def video(folder, out):
    (src,) = folder.glob("*_0008_T.mp4")
    cap = cv.VideoCapture(str(src))
    rows = [
        [
            "frame",
            "sec",
            "v8_x",
            "v8_y",
            "peak_x",
            "peak_y",
            "v7_x",
            "v7_y",
            "event",
            "ratio",
            "distance_px",
            "peak_in_box",
        ]
    ]
    t = Tracker("v8")
    v7 = Tracker("v7")
    for i in range(int(cap.get(7))):
        ok, f = cap.read()
        if not ok:
            raise RuntimeError(i)
        hit = t.update(f)
        other = v7.update(f)
        fresh = Tracker("v8").update(f)
        if hit is None:
            rows.append([i, i / 30, *[""] * 6, "lost", "", "", ""])
            continue
        x, y = hit[:2]
        u, v = fresh[:2]
        rows.append(
            [
                i,
                i / 30,
                x,
                y,
                u,
                v,
                *other[:2],
                t.selector.event,
                t.selector.ratio,
                np.hypot(x - u, y - v),
                int(max(abs(x - u), abs(y - v)) <= 28),
            ]
        )
    assert not cap.read()[0]
    cap.release()
    write(out, "0008.csv", rows)


if __name__ == "__main__":
    folder, out = inputs()
    write(
        out,
        "inputs.csv",
        [["name", "sha256"]]
        + [
            [p.name, digest(p)]
            for n in ("0008", *IDS)
            for p in folder.glob("*_" + n + "_T.*")
            if p.suffix.lower() in (".mp4", ".jpeg")
        ],
    )
    video(folder, out)
