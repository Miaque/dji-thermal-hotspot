"""按原片和窗口汇总，分开报告训练内与分组留出结果。"""

import sys
from pathlib import Path

from audit8 import ROOT, write
from merge_tracks import extra
from summary9 import read


def report(out):
    results = [
        [
            "输入",
            "信号窗口",
            "方法",
            "视图数",
            "命中数",
            "覆盖率%",
            "平均信号差",
            "辅助框数",
            "未覆盖前1%信号的辅助框",
        ]
    ]
    data = read(out / "check.csv")
    if len(data) != 3960:
        raise ValueError("照片回归未完成")
    for whole in [True, False]:
        for k in ("5", "15"):
            for variant, name in [
                ("old", "V9"),
                ("final", "优化后"),
                ("held", "信号分支分组留出"),
            ]:
                a = [
                    r
                    for r in data
                    if (r["direction"] == "full") == whole
                    and r["variant"] == variant
                    and r["window"] == k
                ]

                def total(key):
                    return sum(int(r[key]) for r in a)

                results.append(
                    [
                        "整图" if whole else "平移",
                        k,
                        name,
                        len(a),
                        total("hit"),
                        round(total("hit") * 100 / len(a), 2),
                        round(sum(float(r["gap"]) for r in a) / len(a), 3),
                        total("boxes"),
                        total("below_top_1pct"),
                    ]
                )
    write(out, "signal-summary.csv", results)
    for row in results:
        print(*row)
    for folder in (ROOT / "artifacts/v9final", out):
        frames = boxes = flashes = 0
        for path in sorted(folder.glob("000?.csv")):
            rows = read(path)
            frames += len(rows)
            groups = [set(p[2] for p in extra(r)) for r in rows]
            boxes += sum(map(len, groups))
            padded = [set(), *groups, set()]
            flashes += sum(
                len(current - prev - nxt)
                for prev, current, nxt in zip(padded, groups, padded[2:])
            )
        print(folder.name, frames, boxes, flashes)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
