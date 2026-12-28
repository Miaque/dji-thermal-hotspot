import unittest
from pathlib import Path
import zipfile
import numpy as np
from hotspot import Tracker


class BaselineTests(unittest.TestCase):
    def test_models_match_archives(self):
        root = Path(__file__).resolve().parents[1]
        for version in (6, 7):
            with zipfile.ZipFile(
                next((root / "baseline").glob(f"V{version}*.zip"))
            ) as archive:
                for name in ["weights6.npz"] + (["dual7.npy"] if version == 7 else []):
                    self.assertEqual(
                        archive.read(name), (root / "models" / name).read_bytes()
                    )

    def test_detection_and_loss(self):
        for version in ("v6", "v7"):
            tracker = Tracker(version)
            frame = np.zeros((360, 450, 3), dtype=np.uint8)
            self.assertIsNone(tracker.update(frame))
            frame[80:90, 150:160, 2] = 255
            x, y, value = tracker.update(frame)
            self.assertLessEqual(abs(x - 310) + abs(y - 170), 4)
            self.assertTrue(np.isfinite(value))
            self.assertIsNone(tracker.update(frame * 0))
            self.assertIsNone(tracker.prev)

    def test_history_prefers_previous_target(self):
        for version in ("v6", "v7"):
            tracker = Tracker(version)
            frame = np.zeros((360, 450, 3), dtype=np.uint8)
            frame[80:90, 150:160, 2] = 230
            tracker.update(frame)
            frame[200:210, 300:310, 2] = 255
            self.assertLess(tracker.update(frame)[0], 400)
            self.assertGreater(Tracker(version).update(frame)[0], 500)
