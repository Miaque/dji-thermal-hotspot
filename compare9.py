"""按原始 30 fps 和六段逐帧表渲染 V8/V9，同步无声。"""

import argparse
import csv
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np

from audit8 import ROOT
from main import draw_box, draw_values, label
from merge_tracks import extra


def render(folder, tables, output, nvenc, final=False, temperatures=None):
    codec = (
        [
            "h264_nvenc",
            "-preset",
            "p4",
            "-b:v",
            "11M",
            "-maxrate",
            "17M",
            "-bufsize",
            "24M",
        ]
        if nvenc
        else ["libx264", "-preset", "veryfast", "-crf", "19"]
    )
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
        "1600x752",
        "-r",
        "30",
        "-i",
        "-",
        "-c:v",
        *codec,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    canvas = np.full((752, 1600, 3), [41, 28, 16], np.uint8)
    canvas[6:46, :800] = label(
        "优化前    /    上次交付" if final else "V8    /    主热点跟踪", 800
    )
    canvas[6:46, 800:] = label(
        "优化后    /    小热点与连续帧确认"
        if final
        else "V9    /    主热点跟踪  +  小热点候选",
        800,
    )
    canvas[50:54, :800] = (5, 50, 255)
    canvas[50:54, 800:] = (245, 235, 40)
    canvas[700:740, 500:840] = label("红框   主热点", 340)
    canvas[700:740, 1200:] = label(
        "温度为模型估算，非实测" if temperatures else "仅比较位置，未标注温度", 400
    )
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for clip in ("0002", "0003", "0004", "0005", "0006", "0008"):
            with (tables / (clip + ".csv")).open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            if final:
                with (ROOT / "artifacts/release" / (clip + ".csv")).open(
                    encoding="utf-8-sig"
                ) as old:
                    baseline = list(csv.DictReader(old))
                if len(rows) != len(baseline):
                    raise ValueError(clip)
            if temperatures:
                if not final:
                    raise ValueError("温度表仅用于最终对比")
                with (temperatures / (clip + ".csv")).open(encoding="utf-8-sig") as f:
                    temps = list(csv.DictReader(f))
                if len(temps) != len(rows):
                    raise ValueError(clip)
            (p,) = folder.glob(f"*_{clip}_T.mp4")
            cap = cv.VideoCapture(str(p))
            canvas[700:740, :160] = label("片段  " + clip, 160)
            try:
                if len(rows) != cap.get(7) or cap.get(5) != 30:
                    raise ValueError(clip)
                for i, r in enumerate(rows):
                    ok, f = cap.read()
                    if not ok or int(r["frame"]) != i:
                        raise ValueError((clip, i))
                    img = cv.resize(f, (800, 640), interpolation=cv.INTER_AREA)
                    draw_box(img, int(r["x"]), int(r["y"]))
                    if final:
                        left = img.copy()
                        ref = baseline[i]
                        if any(
                            ref[key] != r[key] for key in ("x", "y", "event", "frame")
                        ):
                            raise ValueError((i, clip))
                        for key in ("1", "2"):
                            if ref["x" + key]:
                                draw_box(
                                    left, int(ref["x" + key]), int(ref["y" + key]), True
                                )
                        canvas[54:694, :800] = left
                    else:
                        canvas[54:694, :800] = img
                    n = 0
                    for j in ("1", "2"):
                        if r["x" + j]:
                            draw_box(img, int(r["x" + j]), int(r["y" + j]), True)
                            n += 1
                    canvas[54:694, 800:] = img
                    if temperatures:
                        temp = temps[i]
                        if int(temp["frame"]) != i:
                            raise ValueError(i)
                        for col, key, row in ((0, "left", ref), (800, "right", r)):
                            readings = [
                                (
                                    int(r["x"]),
                                    int(r["y"]),
                                    float(temp["primary"]),
                                    False,
                                )
                            ]
                            readings.extend(
                                (x, y, float(temp[key + str(j)]), True)
                                for j, (x, y, _) in enumerate(extra(row), 1)
                            )
                            draw_values(canvas[54:694, col : col + 800], readings)
                    canvas[54:694, 798:802] = (41, 28, 16)
                    canvas[700:740, 840:1200] = label(
                        "青框   辅助候选" if final else f"青框   小热点候选   × {n}",
                        360,
                    )
                    canvas[700:740, 160:500] = [41, 28, 16]
                    cv.putText(
                        canvas,
                        f"{i / 30:05.2f} s   /   {len(rows) / 30:05.2f} s",
                        (186, 729),
                        0,
                        0.72,
                        (250, 238, 225),
                        2,
                        cv.LINE_AA,
                    )
                    canvas[746:] = [55, 44, 30]
                    canvas[746:, : round(1600 * (i + 1) / len(rows))] = [245, 235, 40]
                    enc.stdin.write(canvas.tobytes())
            finally:
                cap.release()
            print(clip, len(rows), flush=True)
    if enc.returncode:
        raise RuntimeError("编码失败")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("folder", "tables", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--nvenc", action="store_true")
    parser.add_argument("--temperatures", type=Path)
    parser.add_argument("--final", action="store_true")
    cv.setNumThreads(2)
    render(**vars(parser.parse_args()))
