"""单个视频任务的独立进程，标准输出只传递结构化结果。"""

import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import cv2 as cv

MAX_FRAMES = 54000
PROBE_ERRORS = (
    ValueError,
    OSError,
    KeyError,
    IndexError,
    ZeroDivisionError,
    subprocess.CalledProcessError,
    cv.error,
)


def inspect_video(path, output=False):
    with path.open("rb") as f:
        header = f.read(12)
    if header[4:8] != b"ftyp" or header[8:12].lower().startswith(
        (b"qt ", b"3gp", b"3g2", b"mjp", b"m4a")
    ):
        raise ValueError("UNSUPPORTED_MEDIA")
    data = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames,codec_name,pix_fmt",
            "-of",
            "json",
            str(path),
        ]
    )
    stream = json.loads(data)["streams"][0]
    w, h = stream["width"], stream["height"]
    fps = float(Fraction(stream["avg_frame_rate"]))
    n = stream.get("nb_frames", "0")
    frames = int(n) if n.isdigit() else 0
    if output:
        if (w, h, stream["codec_name"], stream["pix_fmt"]) != (
            900,
            760,
            "h264",
            "yuv420p",
        ):
            raise ValueError("ENCODE_FAILED")
    else:
        if w * 4 != h * 5:
            raise ValueError("INVALID_ASPECT_RATIO")
        if not (320 <= w <= 3840 and 1 <= fps <= 60 and frames <= MAX_FRAMES):
            raise ValueError("VIDEO_LIMIT_EXCEEDED")
    cap = cv.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        if not ok or frame.shape[:2] != (h, w):
            raise ValueError("INVALID_VIDEO")
        if output and not frames:
            frames = 1
            while cap.grab():
                frames += 1
    finally:
        cap.release()
    return {"fps": fps, "frames": frames}


def process(folder, metadata, options, gpu=False):
    from main import RenderError, render

    cv.setNumThreads(3)
    part = folder / "result.part.mp4"
    try:
        result = render(
            folder / "input.mp4",
            part,
            "final",
            options=options,
            metadata=metadata,
            max_frames=MAX_FRAMES,
            gpu=gpu,
        )
    except RenderError as exc:
        return {"code": str(exc)}
    try:
        check = inspect_video(part, True)
    except PROBE_ERRORS:
        return {"code": "ENCODE_FAILED"}
    if not math.isclose(result["fps"], check["fps"], abs_tol=0.001):
        return {"code": "ENCODE_FAILED"}
    if check["frames"] != result["written"]:
        return {"code": "FRAME_COUNT_MISMATCH"}
    part.replace(folder / "result.mp4")
    return result


if __name__ == "__main__":
    # 等待父进程完成进程组或 Windows Job 设置后再创建子进程。
    args = json.loads(sys.stdin.readline())
    folder = Path(sys.argv[1])
    if args:
        result = process(folder, **args)
    else:
        try:
            result = inspect_video(folder / "input.mp4")
        except PROBE_ERRORS as exc:
            code = str(exc)
            if code not in (
                "UNSUPPORTED_MEDIA",
                "INVALID_ASPECT_RATIO",
                "VIDEO_LIMIT_EXCEEDED",
            ):
                code = "INVALID_VIDEO"
            result = {"code": code}
    print(json.dumps(result))
