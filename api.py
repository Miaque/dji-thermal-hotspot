"""Windows 单机视频 API。仅启动一个 Uvicorn worker。"""

import asyncio
import errno
import hmac
import os
import shutil
import subprocess
import sys
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.formparsers import (
    MultiPartException,
    MultiPartParser,
    parse_options_header,
)
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, StreamingResponse

from jobs import Jobs, available, run_worker

LIMIT = 1024**3
OPTIONS = ("show_aux_boxes", "show_temperature")
BASE = "/api/v1/jobs"


def fail(status, code, message, headers=None):
    raise HTTPException(status, {"code": code, "message": message}, headers)


def busy(code):
    fail(503, code, "资源不足，请稍后重试", {"Retry-After": "3"})


def invalid():
    fail(422, "INVALID_FIELD", "请检查文件、字段名称、重复字段及布尔值")


class Upload(MultiPartParser):
    """保留 Starlette 的分段解析和异步写入，文件直接落到任务目录。"""

    complete = False
    size = 0

    def on_headers_finished(self):
        disposition, opts = parse_options_header(self._current_part.content_disposition)
        if disposition != b"form-data" or b"name" not in opts:
            raise MultiPartException("invalid disposition")
        name = opts[b"name"]
        if b"filename" in opts:
            if name != b"file" or self._current_files:
                invalid()
            self._current_files += 1
            self._current_part.field_name = "file"
            self._current_part.file = UploadFile(
                self.dest, size=0, filename="input.mp4"
            )
        else:
            if (
                name not in (b"show_aux_boxes", b"show_temperature")
                or self._current_fields >= 2
            ):
                invalid()
            super().on_headers_finished()

    def on_part_data(self, data, start, end):
        if self._current_part.file:
            self.size += end - start
            if self.size > LIMIT:
                fail(413, "FILE_TOO_LARGE", "文件超过 1 GiB")
            if not available(self.folder, end - start):
                busy("STORAGE_UNAVAILABLE")
        elif len(self._current_part.data) + end - start > 5:
            invalid()
        super().on_part_data(data, start, end)

    def on_end(self):
        self.complete = True

    async def receive(self, folder):
        self.folder = folder
        try:
            with (folder / "input.mp4").open("x+b") as self.dest:
                form = await self.parse()
        except (MultiPartException, ValueError):
            fail(400, "BAD_REQUEST", "无法解析 multipart 表单")
        if not self.complete:
            fail(400, "BAD_REQUEST", "表单未传输完整")
        if not self.size or len(form.multi_items()) != len(form):
            invalid()
        if any(form.get(k, "true") not in ("true", "false") for k in OPTIONS):
            invalid()
        return {k: form.get(k, "true") == "true" for k in OPTIONS}


@asynccontextmanager
async def lifespan(app):
    from main import label

    token = os.getenv("HOTSPOT_TOKEN", "")
    if not token.strip() or not token.isascii():
        raise RuntimeError("请设置 HOTSPOT_TOKEN")
    app.state.auth = ("Bearer " + token).encode()
    label("红框主热点", 900)
    if (
        sys.version_info[:2] != (3, 12)
        or not shutil.which("ffprobe")
        or b" libx264 "
        not in await asyncio.to_thread(
            subprocess.check_output, ["ffmpeg", "-hide_banner", "-encoders"]
        )
    ):
        raise RuntimeError("请检查 Python 3.12、ffprobe 和 FFmpeg/libx264")
    root = Path(os.getenv("HOTSPOT_DATA", "artifacts/api")).resolve()
    jobs = app.state.jobs = Jobs(root, gpu=getattr(app.state, "gpu", False))
    jobs.recover()
    task = app.state.worker = asyncio.create_task(jobs.execute())
    try:
        yield
    finally:
        task.cancel()
        try:
            with suppress(asyncio.CancelledError):
                await task
        finally:
            jobs.db.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.exception_handler(HTTPException)
async def http_error(request, exc):
    detail = exc.detail
    if not isinstance(detail, dict):
        detail = {
            "code": {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(
                exc.status_code, "BAD_REQUEST"
            ),
            "message": str(detail),
        }
    return JSONResponse({"error": detail}, exc.status_code, headers=exc.headers)


@app.exception_handler(Exception)
async def internal_error(request, exc):
    return JSONResponse(
        {"error": {"code": "INTERNAL_ERROR", "message": "服务内部错误"}}, 500
    )


def authorize(request):
    if not hmac.compare_digest(
        request.headers.get("authorization", "").encode(), app.state.auth
    ):
        fail(401, "UNAUTHORIZED", "访问凭证无效", {"WWW-Authenticate": "Bearer"})
    return app.state.jobs


@app.get("/healthz")
async def health(request: Request):
    if not request.client or request.client.host not in ("127.0.0.1", "::1"):
        fail(404, "NOT_FOUND", "未找到资源")
    if app.state.worker.done():
        busy("UNAVAILABLE")
    return {"status": "ok"}


@app.post(BASE)
async def submit(request: Request):
    jobs = authorize(request)
    if (
        parse_options_header(request.headers.get("content-type", ""))[0]
        != b"multipart/form-data"
    ):
        fail(415, "UNSUPPORTED_MEDIA", "请使用 multipart/form-data")
    if jobs.uploading:
        busy("UPLOAD_BUSY")
    if jobs.full() or app.state.worker.done():
        busy("QUEUE_FULL")
    if not available(jobs.root, LIMIT):
        busy("STORAGE_UNAVAILABLE")
    key = jobs.uploading = str(uuid4())
    folder = jobs.root / key
    queued = False
    try:
        folder.mkdir()
        options = await Upload(request.headers, request.stream()).receive(folder)
        metadata = await run_worker(folder)
        code = metadata.get("code")
        if code == "STORAGE_UNAVAILABLE":
            busy(code)
        if code:
            fail(
                415 if code == "UNSUPPORTED_MEDIA" else 422,
                code,
                {
                    "UNSUPPORTED_MEDIA": "请上传 MP4 文件",
                    "INVALID_ASPECT_RATIO": "仅支持 5:4 红外视频",
                    "VIDEO_LIMIT_EXCEEDED": "视频尺寸、帧率或帧数超限",
                }.get(code, "视频探测或解码失败"),
            )
        queued = jobs.enqueue(key, options, metadata)
        if not queued:
            busy("QUEUE_FULL")
        return JSONResponse(jobs.get(key), 202, headers={"Location": f"{BASE}/{key}"})
    except (ClientDisconnect, ConnectionError):
        fail(400, "BAD_REQUEST", "上传连接中断")
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            busy("STORAGE_UNAVAILABLE")
        raise
    finally:
        jobs.uploading = None
        if not queued:
            shutil.rmtree(folder, ignore_errors=True)


def lookup(request, id):
    item = authorize(request).get(id)
    if not item:
        fail(404, "JOB_NOT_FOUND", "任务不存在或已过期")
    return item


@app.get(BASE + "/{id}")
async def status(request: Request, id: str):
    return JSONResponse(lookup(request, id), headers={"Cache-Control": "no-store"})


@app.get(BASE + "/{id}/result")
async def result(request: Request, id: str):
    item = lookup(request, id)
    if item["status"] == "failed":
        fail(409, "JOB_FAILED", "任务已失败，请查询详情")
    if item["status"] != "succeeded":
        fail(409, "RESULT_NOT_READY", "请稍后再下载")
    path = app.state.jobs.root / id / "result.mp4"
    file = path.open("rb")

    async def chunks():
        try:
            while data := await asyncio.to_thread(file.read, 256 * 1024):
                yield data
        finally:
            file.close()

    return StreamingResponse(
        chunks(),
        media_type="video/mp4",
        headers={
            "Content-Length": str(path.stat().st_size),
            "Content-Disposition": f'attachment; filename="hotspots-{id}.mp4"',
        },
    )


if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu", action="store_true", help="使用 OpenCL 加速 final 检测"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument(
        "--ssl-certfile",
        default=os.getenv("HOTSPOT_CERT"),
        required=not os.getenv("HOTSPOT_CERT"),
    )
    parser.add_argument(
        "--ssl-keyfile",
        default=os.getenv("HOTSPOT_KEY"),
        required=not os.getenv("HOTSPOT_KEY"),
    )
    args = parser.parse_args()
    app.state.gpu = args.gpu
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        access_log=False,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
    )
