"""将伪彩色红外视频导出为单版或双屏 H.264 预览。"""

import argparse
import subprocess
from functools import lru_cache
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from hotspot import Tracker


@lru_cache(128)
def label(text, width):
    image = Image.new("RGB", (width, 40), "#101c29")
    font = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 20)
    ImageDraw.Draw(image).text(
        (width // 2, 19), text, fill="white", font=font, anchor="mm"
    )
    return np.asarray(image)[:, :, ::-1]


def annotate(frame, tracker):
    image = cv.resize(frame, (900, 720), interpolation=cv.INTER_AREA)
    hit = tracker.update(frame)
    if hit is not None:
        x, y, value = hit
        for color, width in [((5, 9, 13), 9), ((10, 10, 238), 5)]:
            cv.rectangle(
                image,
                (max(5, x - 28), max(5, y - 28)),
                (min(894, x + 28), min(714, y + 28)),
                color,
                width,
                cv.LINE_AA,
            )
        left = max(3, min(729, x - 28))
        top = y - 76 if y >= 80 else y + 36
        image[top : top + 40, left : left + 168] = label(f"估算 ≈ {value:.0f} °C", 168)
    header = label(
        tracker.version.upper()
        + "   |   "
        + ("温度为模型估算，非实测" if hit else "未检出热点"),
        900,
    )
    return np.vstack((header, image))


def render(src, dst, mode):
    if dst.exists():
        raise FileExistsError(dst)
    if dst.suffix.lower() != ".mp4":
        raise ValueError("输出文件须为 MP4")
    cap = cv.VideoCapture(str(src))
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        expected = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        if not ok or fps <= 0:
            raise ValueError(f"无法读取 {src}")
        height, width = frame.shape[:2]
        if width * 4 != height * 5:
            raise ValueError("仅支持 5:4 红外视频")
        versions = ["v6", "v7"] if mode == "compare" else [mode]
        trackers = [Tracker(v) for v in versions]
        dst.parent.mkdir(parents=True, exist_ok=True)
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
            f"{900 * len(trackers)}x760",
            "-r",
            str(fps),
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
            str(dst),
        ]
        count = 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            while ok:
                image = np.hstack([annotate(frame, t) for t in trackers])
                enc.stdin.write(image.tobytes())
                count += 1
                ok, frame = cap.read()
        if enc.returncode or (expected > 0 and count != expected):
            raise RuntimeError(
                f"导出异常，已处理 {count}/{expected} 帧，请检查输出文件"
            )
        print(f"{dst}  {count} 帧")
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["v6", "v7", "compare"], default="v6")
    args = parser.parse_args()
    render(args.input, args.output, args.mode)
