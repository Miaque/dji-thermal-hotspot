"""用既有屋面锚点检查支持范围，禁止向屋面外推。"""

import csv
import json

import cv2 as cv
import numpy as np

from audit8 import ROOT, inputs, write
from verify_photos import read_pair


def project(m, points):
    return cv.perspectiveTransform(np.float32(points)[None], m)[0]


def run(folder, out):
    meta = json.loads((ROOT / "baseline/0008-roof.json").read_text())
    with (out / "0008.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    results = [
        [
            "photo",
            "frame",
            "median_px",
            "max_px",
            "window",
            "whole_peak",
            "roof_peak",
            "whole_peak_on_roof",
            "v8_margin",
            "fresh_margin",
            "v8_peak_inside",
            "fresh_peak_inside",
        ]
    ]
    for code, case in meta.items():
        (p,) = folder.glob(f"*_{code}_T.jpeg")
        _, raw = read_pair(p)
        mat = np.array(case["matrix"])
        err = np.linalg.norm(project(mat, case["check"]) - case["target"], axis=1)
        poly = cv.convexHull(np.float32(case["anchors"]))
        roof = cv.convexHull(project(mat, case["anchors"]))
        mask = cv.fillConvexPoly(
            np.zeros(raw.shape, "uint8"), roof.round().astype("int32"), 1
        )
        row = rows[case["frame"]]
        centers = [
            np.array([float(row[v + "_x"]), float(row[v + "_y"])]) * 640 / 900
            for v in ("v8", "peak")
        ]
        margins = [cv.pointPolygonTest(poly, tuple(c), True) for c in centers]
        for k in (5, 15):
            avg = cv.blur(raw, (k, k))
            inner = cv.erode(mask, np.ones((k, k), "uint8"))
            _, best, _, xy = cv.minMaxLoc(avg, mask=inner)
            pad = k // 2
            allbest = avg[pad:-pad, pad:-pad].max()
            peak = project(np.linalg.inv(mat), [xy])[0]
            hits = [int(np.max(abs(c - peak)) <= 28 * 640 / 900) for c in centers]
            results.append(
                [
                    code,
                    case["frame"],
                    np.median(err),
                    err.max(),
                    k,
                    allbest,
                    best,
                    int(best == allbest),
                    *margins,
                    *hits,
                ]
            )
    write(out, "roof.csv", results)


if __name__ == "__main__":
    folder, out = inputs()
    run(folder, out)
