import unittest

import numpy as np

from main import draw_values
from temperature import Estimates, channels


class TemperatureTests(unittest.TestCase):
    def test_track_history_is_independent(self):
        a = np.zeros((360, 450, 3), np.uint8)
        a[70:95, 70:95, 2] = 180
        planes = channels(a)
        p, q = (160, 160, 1), (350, 310, 2)
        t = Estimates()
        first = t.update(planes, [p, q], {})
        self.assertNotEqual(first[0], first[1])
        self.assertTrue(np.allclose(t.update(planes, [q, p], {}), first[::-1]))
        t.update(planes, [], {})
        self.assertFalse(t.history)

    def test_labels_at_edges(self):
        image = np.zeros((640, 800, 3), np.uint8)
        draw_values(
            image, [(0, 0, 50, False), (898, 718, 65, True), (40, 40, 59, True)]
        )
        self.assertTrue(image.any())
