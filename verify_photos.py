"""复核本批 M4TD 照片的 V7 信号分支和 V8 初始定位，不写入冻结权重。"""

import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image
from hotspot import Tracker, dual, fusion

IDS = ("0009", "0011", "0012", "0013")


def read_pair(path):
    with Image.open(path) as image:
        payload = b"".join(data for key, data in image.applist if key == "APP3")
    if len(payload) != 655360:
        raise ValueError(f"{path} 的 APP3 与基线格式不一致")
    # 四张原图均已逐像素与 DJI SDK 的 dirp_get_original_raw 核对。
    signal = (np.frombuffer(payload, "<u2").reshape(512, 640) // 4).astype("f")
    frame = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
    return frame, signal


def samples(frame, signal):
    b, g, r = cv.split(
        cv.resize(frame, (640, 512), interpolation=cv.INTER_AREA).astype("f") / 255
    )
    z = cv.merge([r, g, b, r * r, g * g, b * b, r * g, g * b, r * b])
    features = np.dstack([cv.blur(z, (j, j)) for j in (5, 15, 31)])
    targets = np.dstack([cv.blur(signal, (j, j)) for j in (5, 15)])
    return features[::3, ::3].reshape(-1, 27), targets[::3, ::3].reshape(-1, 2)


def fit(pairs):
    features, targets = zip(*pairs)
    a = np.vstack(features).astype(float)
    h = np.c_[np.ones(len(a)), a]
    y = np.vstack(targets).astype(float)
    y -= y.mean(0)
    wt = 1 + np.maximum(y[:, 0:1] / 30, 0) ** 2
    return np.linalg.solve(
        h.T @ (wt * h) + np.diag([0] + [5] * 27), h.T @ (wt * y)
    ).astype("f")


def main(folder):
    photos = []
    for code in IDS:
        (path,) = folder.glob(f"*_{code}_T.jpeg")
        photos.append(read_pair(path))
    training = [samples(*pair) for pair in photos]
    weights = fit(training)
    np.testing.assert_allclose(weights, dual, rtol=1e-5, atol=1e-5)
    with (Path(__file__).parent / "baseline" / "V7-照片验证.csv").open(
        encoding="utf-8-sig"
    ) as f:
        rows = list(csv.reader(f))[1:]
    for i, (frame, signal) in enumerate(photos):
        held = fit([pair for j, pair in enumerate(training) if i // 2 != j // 2])
        b, g, r = cv.split(cv.resize(frame, (450, 360), interpolation=cv.INTER_AREA))
        red = cv.subtract(r, cv.max(g, b))
        score = cv.boxFilter(
            red, cv.CV_16U, (10, 10), normalize=False, borderType=cv.BORDER_CONSTANT
        )
        for j, field in enumerate(
            (score, fusion(frame, score, held), fusion(frame, score, weights))
        ):
            x, y = cv.minMaxLoc(field)[3]
            x, y = round(x * 640 / 450), round(y * 640 / 450)
            line = rows[3 * i + j]
            if line[0] != IDS[i] or [x, y] != list(map(int, line[2:4])):
                raise ValueError(line)
            values = [cv.blur(signal, (k, k))[y, x] for k in (5, 15)]
            np.testing.assert_allclose(
                values, [float(line[4]), float(line[6])], rtol=0, atol=0.006
            )
        v8 = Tracker("v8").update(frame)
        if v8 is None or v8 != Tracker("v7").update(frame):
            raise ValueError(IDS[i])
        np.testing.assert_equal([round(a * 640 / 900) for a in v8[:2]], [x, y])
        print(IDS[i], "V8 OK", x, y, *values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
