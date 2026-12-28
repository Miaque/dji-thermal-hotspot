import numpy as np

from audit8 import inputs, write
from detector import Detector
from tracker9 import Tracker9


def probe(out):
    rows = [["pattern", "frames", "original_extra", "final_extra"]]
    for mode in ("sparse", "flash", "repeated", "uniform"):
        old = Tracker9()
        new = Detector()
        hits = [0, 0]
        rng = np.random.default_rng(123)
        for i in range(12):
            f = np.full((512, 640, 3), 72, np.uint8)
            if mode == "sparse":
                f[rng.random(f.shape[:2]) < 0.01, 2] = 255
            if mode == "flash" and i % 4 < 2:
                f[100:114, 110:124, 2] = 220
                f[250:264, 410:424, 2] = 220
            if mode == "repeated":
                for y in range(40, 510, 60):
                    f[y : y + 5, :, 2] = 140
            for j, t in enumerate((old, new)):
                t.follow(f, None)
                hits[j] += len(t.extra)
        rows.append([mode, 12, *hits])
    print(rows)
    write(out, "noise.csv", rows)


if __name__ == "__main__":
    probe(inputs()[1])
