"""将伪彩色红外视频导出为单版、双屏或三屏 H.264 预览。"""

import argparse
import math
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from detector import Detector, PreviousDetector
from display_filter import confirmed
from hotspot import Tracker
from temperature import Estimates
from tracker9 import Tracker9


@lru_cache(128)
def label(text, width):
    image = Image.new("RGB", (width, 40), "#101c29")
    if sys.platform == "win32":
        font = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 20)
    else:
        font = ImageFont.truetype(
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 20, index=2
        )
    ImageDraw.Draw(image).text(
        (width // 2, 19), text, fill="white", font=font, anchor="mm"
    )
    return np.asarray(image)[:, :, ::-1]


def draw_box(img, x, y, side=False):
    scale = img.shape[1] / 900
    u, v, d = round(x * scale), round(y * scale), round(28 * scale)
    color = (245, 235, 40) if side else (5, 50, 255)
    for width, col in [(7, (12, 15, 17)), (3, color)]:
        cv.rectangle(
            img,
            (max(3, u - d), max(3, v - d)),
            (min(img.shape[1] - 4, u + d), min(img.shape[0] - 4, v + d)),
            col,
            width,
            cv.LINE_AA,
        )


def draw_values(image, readings):
    scale = image.shape[1] / 900
    h, w = image.shape[:2]
    boxes = []
    for x, y, _, _ in readings:
        u, v, d = round(x * scale), round(y * scale), round(28 * scale) + 5
        boxes.append((u - d, v - d, u + d, v + d))
    for (_, _, value, side), (left, t, r, b) in zip(readings, boxes.copy()):
        tag = label(f"≈ {value:.0f} °C", 106)
        width = tag.shape[1]
        mid = (left + r - width) // 2

        def candidate(x, y):
            x = max(4, min(w - width - 4, x))
            y = max(4, min(h - 44, y))
            overlap = sum(
                max(0, min(x + width, c) - max(x, a))
                * max(0, min(y + 40, e) - max(y, d))
                for a, d, c, e in boxes
            )
            return overlap, x, y

        _, x, y = min(
            (
                candidate(*pos)
                for pos in [
                    (mid, t - 40),
                    (mid, b),
                    (r, (t + b) // 2 - 20),
                    (left - width, (t + b) // 2 - 20),
                    (left, t - 40),
                    (left, b),
                    (r - width, t - 40),
                    (r - width, b),
                ]
            ),
            key=lambda q: q[0],
        )
        image[y : y + 40, x : x + width] = tag
        image[y : y + 40, x : x + 5] = (245, 235, 40) if side else (5, 50, 255)
        boxes.append((x - 2, y - 2, x + width + 2, y + 42))


class RenderError(RuntimeError):
    pass


def render_points(
    image, hit, points, title, values, *, show_aux_boxes=True, show_temperature=True
):
    if not show_aux_boxes:
        points, values = [], []
    if hit:
        draw_box(image, *hit[:2])
    for x, y, _ in points:
        draw_box(image, x, y, True)
    readings = [(*hit, False)] if hit else []
    readings.extend(
        (x, y, v, True) for (x, y, _), v in zip(points, values, strict=True)
    )
    if show_temperature:
        draw_values(image, readings)
    if title:
        text = title + "   红框主热点，青框辅助候选   |   温度为模型估算，非实测"
    else:
        text = "红框主热点" + ("，青框辅助候选" if show_aux_boxes else "")
        if show_temperature:
            text += "　｜　温度为模型估算，非实测"
    return np.vstack((label(text, 900), image))


def preview_and_read(cap, frame):
    image = cv.resize(frame, (900, 720), interpolation=cv.INTER_AREA)
    try:
        return image, cap.read()[1]
    except cv.error as exc:
        raise RenderError("DECODE_FAILED") from exc


def stream_comparison(
    cap, first, trackers, *, options=None, max_frames=None, stats=None, pool=None
):
    read = 0
    estimates_left, estimates_right = Estimates(), Estimates()
    history = []
    pending = []
    frame = first
    while frame is not None or pending:
        if frame is not None:
            read += 1
            if max_frames and read > max_frames:
                raise RenderError("VIDEO_LIMIT_EXCEEDED")
            preview = pool.submit(preview_and_read, cap, frame) if pool else None
            t = trackers[-1]
            hit = t.update(frame)
            image, next_frame = (
                preview.result() if preview else preview_and_read(cap, frame)
            )
            planes = t.primary.planes
            left = None
            if len(trackers) > 1:
                original = trackers[0]
                left = render_points(
                    image.copy(),
                    original.update(frame),
                    original.extra,
                    "优化前",
                    estimates_left.update(planes, original.extra, {}),
                )
            pending.append((image, hit, t.extra, left, planes))
            frame = next_frame
        if len(pending) >= 4 or frame is None:
            groups = history + [item[2] for item in pending]
            pic, point, pts, left, planes = pending.pop(0)
            shown = confirmed(groups, len(history))
            right = render_points(
                pic,
                point,
                shown,
                "优化后" if options is None else "",
                estimates_right.update(planes, shown, {}),
                **(options or {}),
            )
            yield np.hstack([left, right]) if left is not None else right
            history = (history + [pts])[-3:]
    if stats is not None:
        stats["read"] = read


def annotate(frame, tracker, positions_only=False):
    image = cv.resize(frame, (900, 720), interpolation=cv.INTER_AREA)
    hit = tracker.update(frame)
    if positions_only:
        if hit:
            draw_box(image, *hit[:2])
        for x, y, _ in getattr(tracker, "extra", []):
            draw_box(image, x, y, True)
        text = (
            "V8   红框为主热点"
            if tracker.version == "v8"
            else ("优化后" if tracker.version == "final" else "V9")
            + "   红框为主热点，青框为小热点候选"
        )
        return np.vstack((label(text, 900), image))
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


def final_detector(gpu):
    if gpu:
        try:
            return Detector(gpu=True)
        except (ImportError, RuntimeError, OSError) as exc:
            warnings.warn(f"GPU 初始化失败，改用 CPU：{exc}", RuntimeWarning)
    return Detector()


def render(src, dst, mode, *, options=None, metadata=None, max_frames=None, gpu=False):
    if gpu and mode != "final":
        raise ValueError("--gpu 仅支持 --mode final")
    if dst.exists():
        raise FileExistsError(dst)
    if dst.suffix.lower() != ".mp4":
        raise ValueError("输出文件须为 MP4")
    cap = cv.VideoCapture(str(src))
    try:
        fps = metadata["fps"] if metadata else cap.get(cv.CAP_PROP_FPS)
        expected = (
            metadata["frames"] if metadata else int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        )
        ok, frame = cap.read()
        if not ok and metadata:
            raise RenderError("DECODE_FAILED")
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"无法读取 {src}")
        height, width = frame.shape[:2]
        if width * 4 != height * 5:
            raise ValueError("仅支持 5:4 红外视频")
        versions = {
            "before-after": ["previous", "final"],
            "compare89": ["v8", "v9"],
            "compare": ["v6", "v7"],
            "compare3": ["v6", "v7", "v8"],
        }.get(mode, [mode])
        trackers = [
            final_detector(gpu)
            if v == "final"
            else PreviousDetector()
            if v == "previous"
            else Tracker9()
            if v == "v9"
            else Tracker(v)
            for v in versions
        ]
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
        stats = {"fps": fps, "expected": expected, "read": 0}
        backend = trackers[-1].gpu if gpu else None
        if gpu:
            stats["device"] = backend.device if backend else "CPU"
        try:
            encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        except OSError as exc:
            raise RenderError("ENCODE_FAILED") from exc
        # 仅 GPU 模式重叠预览缩放和解码，每次最多预读一帧，退出前等待释放读取器。
        with (
            encoder as enc,
            (ThreadPoolExecutor(max_workers=1) if backend else nullcontext()) as pool,
        ):
            if mode in ("final", "before-after"):
                for image in stream_comparison(
                    cap,
                    frame,
                    trackers,
                    options=options,
                    max_frames=max_frames,
                    stats=stats,
                    pool=pool,
                ):
                    enc.stdin.write(image)
                    count += 1
                ok = False
            while ok:
                stats["read"] += 1
                image = np.hstack(
                    [
                        annotate(
                            frame,
                            t,
                            mode in ("v9", "compare89", "final", "before-after"),
                        )
                        for t in trackers
                    ]
                )
                enc.stdin.write(image.tobytes())
                count += 1
                ok, frame = cap.read()
        if enc.returncode:
            raise RenderError("ENCODE_FAILED")
        if stats["read"] != count or (expected > 0 and count != expected):
            raise RenderError("FRAME_COUNT_MISMATCH")
        if metadata is None:
            print(f"{dst}  {count} 帧")
        return {**stats, "written": count}
    except BrokenPipeError as exc:
        raise RenderError("ENCODE_FAILED") from exc
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", action="store_true", help="使用 OpenCL 加速 final 检测")
    parser.add_argument(
        "--mode",
        choices=[
            "final",
            "before-after",
            "v6",
            "v7",
            "v8",
            "v9",
            "compare89",
            "compare",
            "compare3",
        ],
        default="v6",
    )
    args = parser.parse_args()
    if args.gpu and args.mode != "final":
        parser.error("--gpu 仅支持 --mode final")
    render(args.input, args.output, args.mode, gpu=args.gpu)
