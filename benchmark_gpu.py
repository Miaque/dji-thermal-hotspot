"""逐帧比较 final 检测和渲染输入，计时包含视频读写。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import cv2 as cv

import main


def run(src, dst, gpu):
    candidates, shown = [], []
    update, draw = main.Detector.update, main.render_points
    elapsed = 0.0

    def detect(self, frame):
        nonlocal elapsed
        start = perf_counter()
        hit = update(self, frame)
        elapsed += perf_counter() - start
        candidates.append((self.primary.selector.event, self.extra))
        return hit

    def record(image, hit, points, title, values, **options):
        shown.append((hit, points, values))
        return draw(image, hit, points, title, values, **options)

    with (
        patch.object(main.Detector, "update", detect),
        patch.object(main, "render_points", record),
    ):
        start = perf_counter()
        stats = main.render(src, dst, "final", options={}, gpu=gpu)
        total = perf_counter() - start
    if gpu and stats["device"] == "CPU":
        raise RuntimeError("GPU 初始化失败，无法对比")
    rows = list(zip(candidates, shown, strict=True))
    assert len(rows) == stats["written"] == stats["expected"]
    return {
        "device": stats.get("device", "CPU"),
        "seconds": total,
        "detect": elapsed,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(3)
    args.out.mkdir(parents=True, exist_ok=True)
    errors = 0
    for clip in ("0002", "0003", "0004", "0005", "0006", "0008"):
        (src,) = args.folder.glob(f"*_{clip}_T.mp4")
        cpu = args.out / f"{clip}-cpu.json"
        baseline = json.loads(cpu.read_text()) if args.gpu else None
        with TemporaryDirectory() as tmp:
            data = run(src, Path(tmp) / "result.mp4", args.gpu)
        path = args.out / f"{clip}-gpu.json" if args.gpu else cpu
        path.write_text(json.dumps(data, default=float, allow_nan=False))
        n = len(data["rows"])
        print(
            f"{clip} {data['device']} {n} frames "
            f"render={n / data['seconds']:.2f} FPS detect={n / data['detect']:.2f} FPS",
            flush=True,
        )
        if baseline is None:
            continue
        rows = json.loads(path.read_text())["rows"]
        diff = [
            i
            for i, (a, b) in enumerate(zip(baseline["rows"], rows, strict=True))
            if a != b
        ]
        errors += len(diff)
        print(
            f"speedup={baseline['seconds'] / data['seconds']:.2f}x "
            f"diff={len(diff)} frames={diff[:10]}",
            flush=True,
        )
    raise SystemExit(bool(errors))
