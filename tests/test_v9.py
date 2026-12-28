import unittest

import numpy as np

from hotspot import Tracker
from tracker9 import Tracker9


class SmallHotspotTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((512, 640, 3), np.uint8)
        self.frame[60:75, 90:105, 2] = 255
        self.frame[330:341, 380:391, 2] = 250

    def test_confirm_motion_and_loss(self):
        v8 = Tracker("v8")
        v9 = Tracker9()
        for i in range(6):
            f = np.roll(self.frame, 3 * i, axis=1)
            self.assertEqual(v8.update(f), v9.update(f))
            self.assertEqual(len(v9.extra), int(i >= 3))
            if i >= 3:
                x, y, track = v9.extra[0]
                self.assertLess(abs(x - (385 + 3 * i) * 900 / 640), 10)
                self.assertLess(abs(y - 335 * 900 / 640), 10)
                self.assertEqual(track, 1)
        self.assertIsNone(v9.update(self.frame * 0))
        self.assertEqual(v9.extra, [])

    def test_still_and_budget(self):
        self.frame[240:252, 470:482, 2] = 255
        self.frame[340:352, 280:292, 2] = 255
        t = Tracker9()
        x, y, _ = t.update(self.frame, still=True)
        self.assertEqual(len(t.extra), 2)
        for a, b, _ in t.extra:
            self.assertGreater(max(abs(a - x), abs(b - y)), 28)

    def test_no_candidates_on_flat_image(self):
        t = Tracker9()
        t.update(np.full_like(self.frame, 128), still=True)
        self.assertEqual(t.extra, [])
