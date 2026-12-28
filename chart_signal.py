"""四张整图同尺度对照。黄圈仅用于核对。"""

import cv2 as cv
import numpy as np

from audit8 import inputs
from detector import Detector, PreviousDetector
from main import draw_box, label
from verify_photos import IDS, read_pair


def chart(folder, out):
    img = np.full((1272, 1696, 3), [41, 28, 16], np.uint8)
    img[4:44] = label(
        "红框  稳定主目标       青框  补充候选       黄圈  5×5 原始信号最强点       /       仅比较位置",
        1696,
    )
    for j, code in enumerate(IDS):
        f, raw = read_pair(next(folder.glob("*_" + code + "_T.jpeg")))
        z = cv.blur(raw, (5, 5))
        y, x = np.unravel_index(z[2:-2, 2:-2].argmax(), z[2:-2, 2:-2].shape)
        x += 2
        y += 2
        top = 50 + 304 * j
        for k, t in enumerate([PreviousDetector(), Detector()]):
            hit = t.update(f, still=True)
            pic = cv.resize(f, (640, 512), interpolation=cv.INTER_AREA)
            draw_box(pic, *hit[:2])
            for u, v, _ in t.extra:
                draw_box(pic, u, v, True)
            covered = any(
                max(abs(round(u * 640 / 900) - x), abs(round(v * 640 / 900) - y)) <= 19
                for u, v, _ in [hit] + t.extra
            )
            for col, w in [((0, 0, 0), 6), ((0, 230, 255), 3)]:
                cv.circle(pic, (x, y), 10, col, w, cv.LINE_AA)
            left = k * 848
            img[top : top + 40, left : left + 840] = label(
                code
                + ("    原版" if k == 0 else "    优化后")
                + ("    已覆盖" if covered else "    未覆盖"),
                840,
            )
            img[top + 40 : top + 296, left : left + 320] = cv.resize(
                pic, (320, 256), interpolation=cv.INTER_AREA
            )
            cx, cy = np.clip(x, 130, 510), np.clip(y, 64, 448)
            img[top + 40 : top + 296, left + 320 : left + 840] = cv.resize(
                pic[cy - 64 : cy + 64, cx - 130 : cx + 130], (520, 256)
            )
            print(code, t.version, covered, hit[:2], t.extra)
    cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 94])[1].tofile(
        out / "photos.jpg"
    )


if __name__ == "__main__":
    chart(*inputs())
