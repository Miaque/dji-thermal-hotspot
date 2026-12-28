import cv2 as cv
import numpy as np

from audit8 import inputs
from local_signal import MODEL, features, grid, response
from tracker9 import peaks
from verify_photos import IDS, read_pair


def samples(f, r):
    x, m = features(f)
    z = cv.blur(r, (5, 5))
    y = grid(cv.dilate(z, np.ones((13, 13), "uint8"))) - np.median(r)
    return x[m], y[m]


def fit(data):
    cv.setRNGSeed(19)
    model = cv.ml.RTrees_create()
    model.setMaxDepth(12)
    model.setMinSampleCount(5)
    model.setRegressionAccuracy(0)
    model.setTermCriteria((cv.TERM_CRITERIA_MAX_ITER, 48, 0))
    x, y = zip(*data)
    model.train(np.vstack(x), cv.ml.ROW_SAMPLE, np.concatenate(y))
    return model


if __name__ == "__main__":
    folder, out = inputs()
    photos = [read_pair(next(folder.glob("*_" + code + "_T.jpeg"))) for code in IDS]
    train = []
    for f, r in photos:
        group = []
        for size in [(640, 512), (853, 683)]:
            group.append(
                samples(
                    cv.resize(f, size, interpolation=cv.INTER_AREA), cv.resize(r, size)
                )
            )
        train.append(group)
    for omit in (0, 1, None):
        model = fit([pair for i, g in enumerate(train) if i // 2 != omit for pair in g])
        if omit is None:
            model.save(str(MODEL))
        for i, (f, r) in enumerate(photos):
            if omit is not None and i // 2 != omit:
                continue
            p = peaks(response(f, model), None, 4)
            print(
                omit,
                IDS[i],
                [
                    (round(x * 640 / 900), round(y * 640 / 900), round(z))
                    for x, y, z in p
                ],
            )
