"""同一片段内统计跳变与回跳，光流指标只使用三版共同有效帧对。"""

import csv
import sys
from collections import Counter
from pathlib import Path
import numpy as np


def summarize(table, output):
    with table.open(encoding="utf-8-sig") as f:
        data = list(csv.DictReader(f))
    versions = ("V6", "V7", "V8")
    results = []
    errors = {v: [] for v in versions}
    for clip in sorted({r["片段"] for r in data}):
        rows = [r for r in data if r["片段"] == clip]
        common = [r for r in rows if all(r[v + "校正后移动px"] for v in versions)]
        for v in versions:
            xy = np.array([[float(r[v + "中心" + a]) for a in "XY"] for r in rows])
            jumps = np.flatnonzero(np.linalg.norm(np.diff(xy, axis=0), axis=1) > 70) + 1
            returns = sum(
                np.any(np.linalg.norm(xy[j + 1 : j + 11] - xy[j - 1], axis=1) <= 28)
                for j in jumps
            )
            e = np.array([float(r[v + "校正后移动px"]) for r in common])
            errors[v].extend(e)
            results.append(
                [
                    clip,
                    v,
                    len(rows),
                    len(jumps),
                    int(returns),
                    len(e),
                    int(sum(e > 70)),
                    *np.round(np.percentile(e, [50, 90]), 3),
                ]
            )
    for v in versions:
        totals = np.sum([r[2:7] for r in results if r[1] == v], axis=0)
        results.append(
            ["合计", v, *totals, *np.round(np.percentile(errors[v], [50, 90]), 3)]
        )
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "片段",
                "版本",
                "帧数",
                "跳变",
                "10帧内回跳",
                "共同有效帧对",
                "校正后跳变",
                "校正后中位数px",
                "校正后P90像素",
            ]
        )
        writer.writerows(results)
    scores = np.array([float(r["V8相对峰值"]) for r in data])
    print(Counter(r["V8状态"] for r in data))
    print("ratio min/mean/under 80%", scores.min(), scores.mean(), sum(scores < 0.8))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
