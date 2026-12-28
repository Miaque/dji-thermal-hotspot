"""原始信号峰的跨照片复核与融合候选排名。"""

import cv2 as cv
import numpy as np

from audit8 import inputs, write
from hotspot import fusion
from verify_photos import IDS, read_pair


def rank(f, r, k):
    b, g, red = cv.split(cv.resize(f, (450, 360), interpolation=cv.INTER_AREA))
    m = cv.boxFilter(
        cv.subtract(red, cv.max(g, b)),
        cv.CV_16U,
        (10, 10),
        normalize=False,
        borderType=cv.BORDER_CONSTANT,
    )
    score = fusion(f, m)
    z = cv.blur(r, (k, k))
    p = k // 2
    z[:p] = z[-p:] = -np.inf
    z[:, :p] = z[:, -p:] = -np.inf
    y, x = np.unravel_index(z.argmax(), z.shape)
    yy, xx = np.indices(score.shape)
    near = (
        np.maximum(abs(xx * 640 / 450 - x), abs(yy * 640 / 450 - y)) <= 28 * 640 / 900
    )
    strength = score[near].max() / score.max()
    for i in range(1, 101):
        u, v = cv.minMaxLoc(score)[3]
        if near[v, u]:
            return x, y, round(float(strength), 4), i
        score[max(0, v - 14) : v + 15, max(0, u - 14) : u + 15] = -np.inf
    return x, y, round(float(strength), 4), ">100"


def run(folder, out):
    rows = [
        [
            "photo",
            "window",
            "peak_x",
            "peak_y",
            "local_fusion_ratio",
            "rank_nms14",
            "pair",
            "local_matches",
            "median_error",
            "projected_x",
            "projected_y",
            "to_pair_peak_px",
            "pair_local_signal_gap",
        ]
    ]
    data = [read_pair(next(folder.glob("*_" + code + "_T.jpeg"))) for code in IDS]
    sift = cv.SIFT_create()
    desc = [
        sift.detectAndCompute(cv.cvtColor(f, cv.COLOR_BGR2GRAY), None) for f, r in data
    ]
    for i, (f, r) in enumerate(data):
        j = i ^ 1
        (a, d), (b, e) = desc[i], desc[j]
        good = [
            m
            for m, n in cv.BFMatcher().knnMatch(d, e, k=2)
            if m.distance < 0.72 * n.distance
        ]
        src = np.float32([a[m.queryIdx].pt for m in good]) / 2
        dst = np.float32([b[m.trainIdx].pt for m in good]) / 2
        for k in (5, 15):
            x, y, ratio, index = rank(f, r, k)
            near = np.linalg.norm(src - [x, y], axis=1) < 80
            X, Y = src[near], dst[near]
            row = [IDS[i], k, x, y, ratio, index, IDS[j]]
            if len(X) < 6:
                rows.append(row + [len(X)] + [""] * 5)
                continue
            M, mask = cv.estimateAffinePartial2D(X, Y, ransacReprojThreshold=2)
            if M is None or mask.sum() < 6:
                rows.append(row + [0] + [""] * 5)
                continue
            err = np.linalg.norm(cv.transform(X[None], M)[0] - Y, axis=1)[
                mask.ravel() > 0
            ]
            pos = M @ [x, y, 1]
            u, v = np.rint(pos).astype(int)
            z = cv.blur(data[j][1], (k, k))
            pad = k // 2
            z[:pad] = z[-pad:] = -np.inf
            z[:, :pad] = z[:, -pad:] = -np.inf
            dist = gap = ""
            if pad <= u < 640 - pad and pad <= v < 512 - pad:
                dist = np.linalg.norm(pos - cv.minMaxLoc(z)[3])
                gap = z.max() - z[max(0, v - 5) : v + 6, max(0, u - 5) : u + 6].max()
            rows.append(row + [int(mask.sum()), np.median(err), *pos, dist, gap])
    write(out, "peaks.csv", rows)


if __name__ == "__main__":
    folder, out = inputs()
    run(folder, out)
