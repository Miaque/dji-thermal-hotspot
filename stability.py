import sys
from itertools import groupby
from pathlib import Path

from audit8 import ROOT, write
from display_filter import close
from merge_tracks import extra
from summary9 import read


def report(out):
    rows = [
        [
            "文件",
            "方法",
            "帧数",
            "辅助框总数",
            "编号单帧",
            "位置单帧",
            "2至3帧连续段",
            "主框跳变",
        ]
    ]
    for p in sorted(out.glob("000?.csv")):
        before = read(ROOT / "artifacts/release" / p.name)
        after = read(p)
        for a, b in zip(before, after, strict=True):
            if any(a[k] != b[k] for k in ("x", "y", "frame", "event")):
                raise ValueError(p)
        for name, data in [("上次", before), ("本次", after)]:
            pts = [[]] + [extra(r) for r in data] + [[]]
            ids = spatial = 0
            for a, b, c in zip(pts, pts[1:], pts[2:]):
                for point in b:
                    ids += not any(q[2] == point[2] for q in a + c)
                    spatial += not any(close(point, q) for q in a + c)
            jumps = sum(
                sum((int(a[k]) - int(b[k])) ** 2 for k in "xy") > 4900
                for a, b in zip(data, data[1:])
            )
            sets = [{p[2] for p in group} for group in pts]
            runs = [
                len(list(g))
                for i in set.union(*sets)
                for flag, g in groupby(i in s for s in sets)
                if flag
            ]
            rows.append(
                [
                    p.stem,
                    name,
                    len(data),
                    sum(runs),
                    ids,
                    spatial,
                    sum(2 <= n <= 3 for n in runs),
                    jumps,
                ]
            )
    for name in ("上次", "本次"):
        print(name, [sum(r[i] for r in rows[1:] if r[1] == name) for i in range(2, 8)])
    write(out, "stability.csv", rows)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
