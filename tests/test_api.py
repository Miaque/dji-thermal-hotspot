import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import cv2 as cv
import httpx
import numpy as np

import api
import jobs
from detector import Detector
from main import RenderError, render_points, stream_comparison
from video_worker import inspect_video


def sample(path, n=3):
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), 30, (320, 256))
    for _ in range(n):
        writer.write(np.zeros((256, 320, 3), np.uint8))
    writer.release()
    return path.read_bytes()


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, HOTSPOT_TOKEN="test", HOTSPOT_DATA=str(self.root))
        env.start()
        self.addCleanup(env.stop)
        await self.enterAsyncContext(api.lifespan(api.app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api.app),
                base_url="https://localhost",
                headers={"Authorization": "Bearer test"},
            )
        )
        self.url = api.BASE

    async def test_contract(self):
        c = self.client
        for response, status in [
            (await c.get("/healthz"), 200),
            (await c.get(self.url + "/x", headers={"Authorization": "bad"}), 401),
            (await c.get(self.url + "/x"), 404),
            (await c.get(self.url), 405),
            (await c.post(self.url, content=b"x"), 415),
            (
                await c.post(self.url, headers={"Content-Type": "multipart/form-data"}),
                400,
            ),
        ]:
            self.assertEqual(response.status_code, status)
            if status != 200:
                self.assertIn("code", response.json()["error"])
        file = ("file", ("a.mp4", b"x"))
        opt = ("show_temperature", (None, "false"))
        for fields in [
            [file, file],
            [file, opt, opt],
            [opt],
            [("file", ("x", b""))],
            [file, ("extra", (None, "true"))],
            *[[file, ("show_aux_boxes", (None, v))] for v in ("True", "1", "")],
        ]:
            r = await c.post(self.url, files=fields)
            self.assertEqual(
                (r.status_code, r.json()["error"]["code"]), (422, "INVALID_FIELD")
            )
        with patch.object(api, "LIMIT", 0):
            self.assertEqual((await c.post(self.url, files=[file])).status_code, 413)
        with patch.object(api, "available", return_value=False):
            self.assertEqual((await c.post(self.url, files=[file])).status_code, 503)
        self.assertEqual((await c.post(self.url, files=[file])).status_code, 415)
        self.assertFalse(list(self.root.glob("*/input.mp4")))

    async def test_roundtrip(self):
        contents = sample(self.root / "clip.mp4")
        r = await self.client.post(
            self.url,
            files={"file": ("wrong.bin", contents)},
            data={"show_aux_boxes": "false"},
        )
        self.assertEqual(r.status_code, 202, r.text)
        loc = r.headers["location"]
        self.assertEqual(
            r.json()["options"], {"show_temperature": True, "show_aux_boxes": False}
        )
        self.assertEqual((await self.client.get(loc + "/result")).status_code, 409)
        async with asyncio.timeout(30):
            while True:
                job = (await self.client.get(loc)).json()
                if job["finished_at"]:
                    break
                await asyncio.sleep(0.1)
        self.assertEqual(job["status"], "succeeded", job)
        result = await self.client.get(job["result_url"])
        self.assertEqual(
            result.content, (await self.client.get(job["result_url"])).content
        )
        out = self.root / "download.mp4"
        out.write_bytes(result.content)
        self.assertEqual(inspect_video(out, True)["frames"], 3)
        self.assertFalse((self.root / job["id"] / "input.mp4").exists())
        with patch.object(jobs, "TTL", 0):
            self.assertEqual((await self.client.get(loc)).status_code, 404)
            self.assertEqual((await self.client.get(loc + "/result")).status_code, 404)

    async def test_busy_upload_and_failed_job(self):
        started = asyncio.Event()
        resume = asyncio.Event()

        async def pause_probe(folder):
            started.set()
            await resume.wait()
            return {"fps": 30, "frames": 1}

        async def fail_encoder(folder, params):
            return {"code": "ENCODE_FAILED"}

        files = {"file": ("same.mp4", b"x")}
        with (
            patch.object(api, "run_worker", pause_probe),
            patch.object(jobs, "run_worker", fail_encoder),
        ):
            async with asyncio.timeout(5):
                submitting = asyncio.create_task(
                    self.client.post(self.url, files=files)
                )
                await started.wait()
                busy = await self.client.post(self.url, files=files)
                self.assertEqual(busy.status_code, 503)
                self.assertEqual(busy.json()["error"]["code"], "UPLOAD_BUSY")
                resume.set()
                response = await submitting
                loc = response.headers["location"]
                while (job := (await self.client.get(loc)).json())[
                    "status"
                ] != "failed":
                    await asyncio.sleep(0.01)
            self.assertEqual(job["error"]["code"], "ENCODE_FAILED")
            self.assertIsNone(job["result_url"])
            r = await self.client.get(loc + "/result")
            self.assertEqual(r.status_code, 409)
            self.assertEqual(r.json()["error"]["code"], "JOB_FAILED")

    async def test_timeout(self):
        sample(self.root / "input.mp4")
        with patch.object(jobs, "TIMEOUT", 0):
            result = await jobs.run_worker(
                self.root, {"metadata": {"fps": 30, "frames": 3}, "options": {}}
            )
        self.assertEqual(result["code"], "PROCESSING_TIMEOUT")

    async def test_linux_timeout_kills_worker_group(self):
        proc = Mock(pid=1234, returncode=None, wait=AsyncMock())
        with (
            patch.object(jobs, "WINDOWS", False),
            patch.object(jobs, "TIMEOUT", 0),
            patch.object(jobs.asyncio, "create_subprocess_exec", return_value=proc) as spawn,
            patch.object(jobs.os, "killpg", create=True) as killpg,
            patch.object(jobs.signal, "SIGKILL", 9, create=True),
        ):
            result = await jobs.run_worker(self.root, {})
        self.assertEqual(result["code"], "PROCESSING_TIMEOUT")
        self.assertTrue(spawn.call_args.kwargs["start_new_session"])
        killpg.assert_called_once_with(proc.pid, 9)
        proc.wait.assert_awaited_once()

    async def test_upload_disconnect(self):
        async def chunks():
            yield b'--x\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\nabc'
            raise ConnectionError

        r = await self.client.post(
            self.url,
            headers={"Content-Type": "multipart/form-data; boundary=x"},
            content=chunks(),
        )
        self.assertEqual(r.status_code, 400)
        self.assertFalse(list(self.root.glob("*/input.mp4")))
        self.assertIsNone(api.app.state.jobs.uploading)


class QueueTests(unittest.TestCase):
    def test_recovery_capacity_and_download_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q = jobs.Jobs(root)
            try:
                ids = [str(uuid4()) for _ in range(5)]
                for key in ids:
                    (root / key).mkdir()
                    (root / key / "input.mp4").touch()
                    self.assertTrue(q.enqueue(key, {}, {}))
                self.assertFalse(q.enqueue(str(uuid4()), {}, {}))
                key, other = ids[:2]
                (root / key / "result.mp4").touch()
                q.db.execute("UPDATE jobs SET status='running' WHERE id=?", (key,))
                q.recover()
                self.assertEqual(q.get(key)["error"]["code"], "INTERRUPTED")
                self.assertFalse((root / key).exists())
                self.assertTrue((root / other / "input.mp4").exists())
                out = root / other / "result.mp4"
                out.touch()
                q.finish(other, None)
                with patch.object(jobs, "TTL", 0):
                    with out.open("rb"):
                        q.clean()
                        self.assertTrue(out.exists())
                        self.assertIsNone(q.get(other))
                    q.clean()
                    self.assertFalse(out.exists())
            finally:
                q.db.close()

    def test_probe_bounds_and_unknown_count(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            sample(path)
            stream = {"width": 320, "height": 256, "avg_frame_rate": "30/1"}
            for field, value, error in [
                ("width", 321, "INVALID_ASPECT_RATIO"),
                ("avg_frame_rate", "61/1", "VIDEO_LIMIT_EXCEEDED"),
                ("nb_frames", "54001", "VIDEO_LIMIT_EXCEEDED"),
                ("nb_frames", "N/A", None),
            ]:
                data = json.dumps({"streams": [{**stream, field: value}]})
                with patch("video_worker.subprocess.check_output", return_value=data):
                    if error:
                        with self.assertRaisesRegex(ValueError, error):
                            inspect_video(path)
                    else:
                        self.assertEqual(inspect_video(path)["frames"], 0)


class DrawingTests(unittest.TestCase):
    def test_switches(self):
        for aux in (True, False):
            for temp in (True, False):
                image = np.zeros((720, 900, 3), np.uint8)
                with patch("main.draw_values") as values:
                    out = render_points(
                        image,
                        (100, 200, 46),
                        [(600, 200, 1)],
                        "",
                        [55],
                        show_aux_boxes=aux,
                        show_temperature=temp,
                    )
                    self.assertTrue(out[240, 72].any())
                    self.assertEqual(bool(out[240, 572].any()), aux)
                    self.assertEqual(values.called, temp)
                    if temp:
                        self.assertEqual(len(values.call_args.args[1]), 1 + int(aux))

    def test_short_clips_and_frame_limit(self):
        frame = np.zeros((256, 320, 3), np.uint8)
        for n in (1, 2, 3):
            cap = unittest.mock.Mock()
            cap.read.side_effect = [(True, frame)] * (n - 1) + [(False, None)]
            self.assertEqual(
                len(list(stream_comparison(cap, frame, [Detector()], options={}))), n
            )
        cap.read.side_effect = [(True, frame)]
        with self.assertRaisesRegex(RenderError, "VIDEO_LIMIT_EXCEEDED"):
            list(stream_comparison(cap, frame, [Detector()], options={}, max_frames=1))
