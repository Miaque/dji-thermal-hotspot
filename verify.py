"""对照已冻结的逐帧 CSV 运行五段视频。默认测试不会读取外部素材。"""

import argparse
import csv
from pathlib import Path

import cv2 as cv

from hotspot import Tracker

BASELINE = Path(__file__).parent / "baseline" / "0002-0006_逐帧.csv"


def replay(folder, clip):
    with BASELINE.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["片段"] == clip]
    (path,) = folder.glob(f"*_{clip}_T.mp4")
    cap = cv.VideoCapture(str(path))
    trackers = {"V6": Tracker(), "V7": Tracker("v7")}
    errors = []
    try:
        for i, row in enumerate(rows):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"{clip} 第 {i} 帧读取失败")
            for name, tracker in trackers.items():
                result = tracker.update(frame)
                expected = tuple(int(float(row[name + "中心" + a])) for a in "XY")
                if (
                    result is None
                    or result[:2] != expected
                    or abs(result[2] - float(row[name + "估算值非实测"])) > 0.00051
                ):
                    errors.append((i, name, result, expected))
        if not rows or cap.read()[0]:
            raise RuntimeError(f"{clip} 帧数不符")
    finally:
        cap.release()
    print(clip, len(rows), "frames", len(errors), "differences", errors[:2], flush=True)
    return len(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--clip", choices=[f"{i:04}" for i in range(2, 7)])
    args = parser.parse_args()
    cv.setNumThreads(1)
    clips = [args.clip] if args.clip else [f"{i:04}" for i in range(2, 7)]
    raise SystemExit(int(bool(sum(replay(args.folder, c) for c in clips))))
