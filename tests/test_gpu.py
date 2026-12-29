import os
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from detector import Detector
from main import final_detector, render


class BackendTests(unittest.TestCase):
    def test_cpu_default_and_missing_gpu_dependency(self):
        with patch.dict(sys.modules, {"gpu": None}):
            self.assertIsNone(Detector().gpu)
            with self.assertWarnsRegex(RuntimeWarning, "CPU"):
                self.assertIsNone(final_detector(True).gpu)

    def test_unsupported_mode(self):
        with self.assertRaisesRegex(ValueError, "final"):
            render(None, None, "v6", gpu=True)

    def test_api_startup_flag(self):
        script = Path(__file__).resolve().parents[1] / "api.py"
        for flags in ([], ["--gpu"]):
            with (
                patch.dict(os.environ, HOTSPOT_CERT="cert.pem", HOTSPOT_KEY="key.pem"),
                patch.object(sys, "argv", [str(script), *flags]),
                patch("uvicorn.run") as serve,
            ):
                runpy.run_path(str(script), run_name="__main__")
                self.assertEqual(serve.call_args.args[0].state.gpu, bool(flags))

    @unittest.skipUnless(os.getenv("TEST_GPU") == "1", "需要 OpenCL GPU")
    def test_gpu_tracking_and_empty_frames(self):
        cpu, gpu = Detector(), Detector(gpu=True)
        frame = np.zeros((512, 640, 3), np.uint8)
        frame[160:180, 60:80, 2] = 255
        frame[280:300, 400:420, 2] = 240
        for i in range(12):
            f = np.roll(frame, i, axis=1)
            if i in (0, 7, 8):
                f.fill(0)
            self.assertEqual(cpu.update(f), gpu.update(f))
            self.assertEqual(cpu.primary.selector.event, gpu.primary.selector.event)
            self.assertEqual(cpu.extra, gpu.extra)
