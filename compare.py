"""从五段视频和回归表生成三屏对照。"""

import argparse
import csv
import subprocess
from pathlib import Path
import cv2 as cv
import numpy as np
from main import label

NAMES = ["V6   红色强度", "V7   双路融合", "V8   运动预测与切换确认"]
STATUS = {
    "start": "初始定位",
    "track": "持续跟踪",
    "pending": "等待确认",
    "confirmed": "确认切换",
    "timeout": "候选重选",
    "lost_switch": "丢失重选",
}


def render(folder, table, output):
    with table.open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1920x608",
        "-r",
        "30",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    canvas = np.full((608, 1920, 3), [41, 28, 16], np.uint8)
    canvas[564:604, 530:1000] = label("跳变按 900×720 坐标下帧间移动 > 70 px 统计", 470)
    canvas[564:604, 1000:1430] = label("温度为模型估算，非实测", 430)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for n in range(2, 7):
            clip = f"{n:04d}"
            subset = [r for r in rows if r["片段"] == clip]
            (path,) = folder.glob(f"*_{clip}_T.mp4")
            cap = cv.VideoCapture(str(path))
            jumps = [0] * 3
            canvas[564:604, :150] = label(f"片段   {clip}", 150)
            try:
                if abs(cap.get(5) - 30) > 0.01 or len(subset) != int(cap.get(7)):
                    raise ValueError(clip)
                for i, r in enumerate(subset):
                    ok, f = cap.read()
                    if not ok or i != int(float(r["帧号从0起"])):
                        raise RuntimeError((clip, i))
                    frame = cv.resize(f, (640, 512), interpolation=cv.INTER_AREA)
                    for k, name in enumerate(NAMES):
                        panel = canvas[:, 640 * k : 640 * (k + 1)]
                        v = name[:2]
                        jump = float(r[v + "帧间移动px"] or 0) > 70
                        jumps[k] += jump
                        panel[4:44, :380] = label(name, 380)
                        panel[4:44, 380:] = label(f"本段跳变   {jumps[k]} 次", 260)
                        panel[44:48] = (
                            (108, 180, 255)
                            if jump
                            else [(229, 169, 116), (214, 151, 190), (167, 218, 66)][k]
                        )
                        img = panel[48:560]
                        img[:] = frame
                        x, y = [
                            round(float(r[v + "中心" + a]) * 640 / 900) for a in "XY"
                        ]
                        t = float(r[v + "估算值非实测"])
                        for col, w in [((12, 10, 10), 6), ((15, 20, 255), 3)]:
                            cv.rectangle(
                                img,
                                (max(3, x - 20), max(3, y - 20)),
                                (min(636, x + 20), min(508, y + 20)),
                                col,
                                w,
                                cv.LINE_AA,
                            )
                        u = min(535, max(1, x - 20))
                        j = y - 66 if y >= 66 else y + 26
                        img[j : j + 40, u : u + 104] = label(f"≈ {t:.0f} °C", 104)
                    canvas[564:604, 150:530] = [41, 28, 16]
                    cv.putText(
                        canvas,
                        f"{i / 30:05.2f} s   /   {len(subset) / 30:05.2f} s",
                        (186, 592),
                        0,
                        0.75,
                        (242, 238, 225),
                        2,
                        cv.LINE_AA,
                    )
                    canvas[564:604, 1430:] = label("V8    " + STATUS[r["V8状态"]], 490)
                    canvas[604:] = [55, 44, 30]
                    canvas[604:, : round(1920 * (i + 1) / len(subset))] = [167, 218, 66]
                    enc.stdin.write(canvas.tobytes())
            finally:
                cap.release()
            print(clip, jumps, flush=True)
    if enc.returncode:
        raise RuntimeError("FFmpeg 导出失败")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "table", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    cv.setNumThreads(2)
    render(args.folder, args.table, args.output)
