"""final 的 OpenCL 计算，每个视频复用一组固定尺寸的缓冲区。"""

from pathlib import Path

import cv2 as cv
import numpy as np
import pyopencl as cl

from hotspot import dual

N = 640 * 512


class GPU:
    def __init__(self):
        devices = [
            device
            for platform in cl.get_platforms()
            for device in platform.get_devices(device_type=cl.device_type.GPU)
        ]
        if not devices:
            raise RuntimeError("没有可用的 OpenCL GPU")
        self.device = devices[0].name
        ctx = cl.Context([devices[0]])
        self.queue = cl.CommandQueue(ctx)
        source = Path(__file__).with_name("hotspot.cl").read_text(encoding="utf-8")
        program = cl.Program(ctx, source).build()
        self.project = program.project
        self.horizontal = program.horizontal
        self.vertical = program.vertical
        self.features = program.features
        self.aux_rows = program.aux_rows
        self.aux_cols = program.aux_cols
        flags = cl.mem_flags
        self.weights = cl.Buffer(
            ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=dual
        )
        self.image = cl.Buffer(ctx, flags.READ_ONLY, N * 3)
        self.planes = cl.Buffer(ctx, flags.READ_WRITE, 3 * N * 8)
        self.tmp = cl.Buffer(ctx, flags.READ_WRITE, 3 * N * 8)
        self.scores = cl.Buffer(ctx, flags.WRITE_ONLY, N * 8)
        self.colors = cl.Buffer(ctx, flags.READ_WRITE, N * 16)
        self.texture = cl.Buffer(ctx, flags.READ_WRITE, N * 4)
        self.rows = cl.Buffer(ctx, flags.READ_WRITE, 13 * N * 4)
        self.maps = cl.Buffer(ctx, flags.WRITE_ONLY, 3 * N * 4)
        self.host_scores = np.empty((512, 640, 2), np.float32)
        self.host_maps = np.empty((3, 512, 640), np.float32)
        self.uploaded = None

    def prepare(self, frame):
        self.resized = cv.resize(frame, (640, 512), interpolation=cv.INTER_AREA)
        cl.enqueue_copy(self.queue, self.image, self.resized)

    def fusion(self, frame, m):
        self.prepare(frame)
        self.uploaded = frame
        q = self.queue
        self.project(q, (N,), None, self.image, self.weights, self.planes)
        self.horizontal(q, (3 * N,), None, self.planes, self.tmp)
        self.vertical(q, (N,), None, self.tmp, self.weights, self.scores)
        cl.enqueue_copy(q, self.host_scores, self.scores)
        # 主框在 CPU 上跟踪和估温时，GPU 并行计算辅助响应图。
        self.start_response()
        a, b = cv.split(cv.resize(self.host_scores, (450, 360)))
        for plane in (a, b):
            np.maximum(plane, 0, out=plane)
            plane /= max(plane.max(), 1)
        return m.astype("f") / float(m.max()) + 0.25 * (a + b)

    def start_response(self):
        q = self.queue
        self.features(q, (N,), None, self.image, self.colors, self.texture)
        self.aux_rows(q, (13 * N,), None, self.colors, self.texture, self.rows)
        self.aux_cols(q, (N,), None, self.rows, self.maps)
        self.ready = cl.enqueue_copy(q, self.host_maps, self.maps, is_blocking=False)
        q.flush()

    def response(self, frame):
        # 主框未通过红色阈值时会跳过 fusion，辅助框仍需处理本帧。
        if self.uploaded is not frame:
            self.prepare(frame)
            self.start_response()
        self.uploaded = None
        self.ready.wait()
        return self.host_maps[0]
