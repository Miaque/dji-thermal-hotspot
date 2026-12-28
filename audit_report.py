"""生成冻结验证证据图与汇总。"""

import csv

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit8 import inputs, write
from verify_photos import read_pair


def read(out, name):
    with (out / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def summary(pan, out):
    rows = [
        [
            "window",
            "edge_min",
            "views",
            "V8",
            "V7",
            "fresh",
            "fresh_only_vs_V8",
            "V8_only_vs_fresh",
            "V7_only_vs_V8",
            "both_miss_V8_fresh",
        ]
    ]
    for k in ("5", "15"):
        for edge in [0, 15, 30]:
            subset = [
                r
                for r in pan
                if r["window"] == k
                and r["direction"] != "full"
                and all(
                    edge <= int(r[b]) - int(r[c]) < int(r[d]) - edge
                    for b, c, d in [
                        ("peak_x", "left", "width"),
                        ("peak_y", "top", "height"),
                    ]
                )
            ]
            a, b, c = np.array(
                [[r[v + "_hit"] == "1" for v in ("v8", "v7", "fresh")] for r in subset]
            ).T
            rows.append(
                [
                    k,
                    edge,
                    len(a),
                    a.sum(),
                    b.sum(),
                    c.sum(),
                    (c & ~a).sum(),
                    (a & ~c).sum(),
                    (b & ~a).sum(),
                    (~a & ~c).sum(),
                ]
            )
    write(out, "summary.csv", rows)


def chart(pan, folder, out):
    bg = "#101c2b"
    cyan = "#54f0ed"
    gold = "#ffce55"
    white = "#f0f5ff"
    img = Image.new("RGB", (1376, 1376), bg)
    draw = ImageDraw.Draw(img)

    def text(x, y, s, size=22, col=white):
        draw.text(
            (x, y),
            s,
            font=ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", size),
            fill=col,
        )

    text(32, 18, "V8  /  同一处小热点，两次全图重选都未命中", 34)
    text(32, 79, "青框    V8 选择", 23, cyan)
    text(270, 79, "黄圈    5×5 原始信号最强中心", 23, gold)
    text(730, 79, "右侧为 5×5 信号均值，按各图分位拉伸，非温度", 22)
    for i, code in enumerate(["0012", "0013"]):
        f, r = read_pair(next(folder.glob("*_" + code + "_T.jpeg")))
        row = next(
            x
            for x in pan
            if x["photo"] == code and x["window"] == "5" and x["direction"] == "full"
        )
        z = cv.blur(r, (5, 5))
        lo, hi = np.percentile(z, [1, 99.98])
        z = np.clip((z - lo) * 255 / (hi - lo), 0, 255).astype("uint8")
        y = 175 + i * 600
        text(32, y - 49, code + "    V8 框内最高  " + row["v8_best"], 24, cyan)
        text(
            704,
            y - 49,
            "全图最高  " + row["peak"] + "    /    差值  " + row["v8_gap"],
            24,
            gold,
        )
        for x0, pic in [
            (32, cv.resize(f, (640, 512), interpolation=cv.INTER_AREA)[:, :, ::-1]),
            (704, z),
        ]:
            img.paste(Image.fromarray(pic), (x0, y))
            for name, color, radius in [("v8", cyan, 20), ("peak", gold, 15)]:
                u = x0 + int(row[name + "_x"])
                v = y + int(row[name + "_y"])
                fn = draw.rectangle if name == "v8" else draw.ellipse
                for col, w in [("black", 6), (color, 3)]:
                    fn(
                        (u - radius, v - radius, u + radius, v + radius),
                        outline=col,
                        width=w,
                    )
    text(
        32,
        1312,
        "两张照片相隔约 7 秒。局部配准后，两个最强中心相距 0.83 像素（640×512 坐标）。",
        23,
    )
    img.save(out / "evidence.jpg", quality=94)


if __name__ == "__main__":
    folder, out = inputs()
    pan = read(out, "pan.csv")
    summary(pan, out)
    chart(pan, folder, out)
