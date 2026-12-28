import unittest

import numpy as np

from detector import Detector
from hotspot import Tracker
from main import annotate


class DetectorTests(unittest.TestCase):
    def test_flat_and_isolated_pixels(self):
        frame = np.zeros((512, 640, 3), np.uint8)
        frame[::40, ::40, 2] = 255
        t = Detector()
        for _ in range(5):
            self.assertIsNone(t.update(frame))
            self.assertFalse(t.extra)

    def test_primary_and_no_ghosts(self):
        frame = np.zeros((512, 640, 3), np.uint8)
        frame[160:180, 60:80, 2] = 255
        frame[280:300, 400:420, 2] = 240
        v8 = Tracker("v8")
        t = Detector()
        for i in range(6):
            f = np.roll(frame, i, axis=1)
            self.assertEqual(t.update(f), v8.update(f))
            self.assertLessEqual(len(t.extra), 2)
            if i < 3:
                self.assertFalse(t.extra)
        self.assertEqual(annotate(frame * 0, t, True).shape, (760, 900, 3))
        self.assertFalse(t.extra)

    def test_stripe_is_not_a_compact_hotspot(self):
        from detector import compact

        frame = np.zeros((512, 640, 3), np.uint8)
        frame[252:260, :, 2] = 220
        self.assertFalse(compact(frame, (450, 360, 1)))
        frame[:, :311] = 0
        frame[:, 329:] = 0
        self.assertTrue(compact(frame, (450, 360, 1)))

    def test_disagreement_keeps_previous_selection(self):
        from detector import select

        original = [(30, 50, 1), (90, 120, 2)]
        self.assertEqual(select(original, [(420, 500, 3)]), original)
        self.assertEqual(
            select(original, [(32, 49, 2), (420, 500, 3)]),
            [original[0], (420, 500, -3)],
        )
