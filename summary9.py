"""统计主框跳变、辅助框连续显示长度和原始信号覆盖。"""

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from audit8 import ROOT, write


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def summarize(out):
    stats = [
        [
            "片段",
            "帧数",
            "V8与V9主框跳变",
            "主框回跳",
            "无辅助框",
            "一个辅助框",
            "两个辅助框",
            "辅助轨迹数",
            "只显示1帧",
            "辅助显示中位帧数",
        ]
    ]
    for clip in ("0002", "0003", "0004", "0005", "0006", "0008"):
        if not (out / (clip + ".csv")).exists():
            continue
        rows = read(out / (clip + ".csv"))
        xy = np.array([[int(r["x"]), int(r["y"])] for r in rows])
        jumps = np.flatnonzero(np.linalg.norm(np.diff(xy, axis=0), axis=1) > 70) + 1
        returns = sum(
            np.any(np.linalg.norm(xy[j + 1 : j + 11] - xy[j - 1], axis=1) <= 28)
            for j in jumps
        )
        counts = Counter()
        ids = Counter()
        for r in rows:
            shown = [r[k] for k in ("id1", "id2") if r[k]]
            counts[len(shown)] += 1
            ids.update(shown)
        stats.append(
            [
                clip,
                len(rows),
                len(jumps),
                returns,
                counts[0],
                counts[1],
                counts[2],
                len(ids),
                sum(v == 1 for v in ids.values()),
                np.median(list(ids.values())) if ids else 0,
            ]
        )
        print(*stats[-1])
        if clip == "0008":
            ref = read(ROOT / "baseline/audit8/0008.csv")
            extra = sum(
                a["peak_in_box"] == "0"
                and any(
                    b["x" + j]
                    and max(
                        abs(int(b[k + j]) - int(float(a["peak_" + k]))) for k in "xy"
                    )
                    <= 28
                    for j in ("1", "2")
                )
                for a, b in zip(ref, rows, strict=True)
            )
            print("0008 extra fusion hits", extra)
    write(out, "video-summary.csv", stats)
    if not (out / "photos.csv").exists():
        return
    photos = read(out / "photos.csv")
    stats = [
        [
            "来源",
            "窗口",
            "照片",
            "视图数",
            "V8命中",
            "同框数融合命中",
            "V9命中",
            "V8平均差",
            "同框数融合平均差",
            "V9平均差",
            "平均辅助框数",
        ]
    ]
    for full in (True, False):
        for k in ("5", "15"):
            for code in ("0009", "0011", "0012", "0013", "all"):
                a = [
                    r
                    for r in photos
                    if (r["direction"] == "full") == full
                    and r["window"] == k
                    and (code == "all" or code == r["photo"])
                ]
                data = ["整图" if full else "平移", k, code, len(a)]
                for key in ("hit", "gap"):
                    for v in ("v8", "control", "v9"):
                        nums = [float(r[v + "_" + key]) for r in a]
                        data.append(
                            int(sum(nums)) if key == "hit" else round(np.mean(nums), 3)
                        )
                data.append(round(np.mean([int(r["extra"]) for r in a]), 3))
                stats.append(data)
                print(*data)
    write(out, "photo-summary.csv", stats)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
