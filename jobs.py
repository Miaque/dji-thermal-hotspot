"""单进程服务的持久队列。数据库操作均在同一事件循环中执行。"""

import asyncio
import json
import logging
import os
import shutil
import signal
import sqlite3
import sys
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

WINDOWS = sys.platform == "win32"
WORKER_ERRORS = (OSError, ValueError)
if WINDOWS:
    import win32api
    import win32con
    import win32job

    WORKER_ERRORS += (win32api.error,)

RESERVE = 5 * 1024**3
TIMEOUT = 3600
TTL = 86400
MESSAGES = {
    "PROCESSING_TIMEOUT": "处理超时，请缩短视频后重新提交",
    "INTERRUPTED": "服务中断，请重新提交",
    "DECODE_FAILED": "视频解码失败",
    "ENCODE_FAILED": "视频编码或成片校验失败",
    "FRAME_COUNT_MISMATCH": "视频帧数不一致",
    "PROCESSING_FAILED": "视频处理失败",
    "VIDEO_LIMIT_EXCEEDED": "视频超过处理限制",
    "STORAGE_UNAVAILABLE": "存储空间不足",
}


def available(folder, extra=0):
    return shutil.disk_usage(folder).free >= RESERVE + extra


def windows_job():
    job = win32job.CreateJobObject(None, "")
    info_class = win32job.JobObjectExtendedLimitInformation
    info = win32job.QueryInformationJobObject(job, info_class)
    info["BasicLimitInformation"]["LimitFlags"] |= (
        win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    )
    win32job.SetInformationJobObject(job, info_class, info)
    return job


async def run_worker(folder, params=None):
    probe = params is None
    deadline = time.monotonic() + (10 if probe else TIMEOUT)
    job = windows_job() if WINDOWS else None
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        str(Path(__file__).with_name("video_worker.py")),
        str(folder),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=not WINDOWS,
    )
    try:
        if WINDOWS:
            handle = win32api.OpenProcess(
                win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, proc.pid
            )
            try:
                win32job.AssignProcessToJobObject(job, handle)
            finally:
                handle.Close()
        proc.stdin.write(json.dumps(params).encode() + b"\n")
        proc.stdin.close()
        while proc.returncode is None:
            if time.monotonic() >= deadline:
                return {"code": "INVALID_VIDEO" if probe else "PROCESSING_TIMEOUT"}
            if not available(folder):
                return {"code": "STORAGE_UNAVAILABLE"}
            await asyncio.sleep(0.1 if probe else 0.5)
        if proc.returncode:
            return {"code": "INVALID_VIDEO" if probe else "PROCESSING_FAILED"}
        return json.loads(await proc.stdout.read())
    finally:
        proc.stdin.close()
        if WINDOWS:
            job.Close()
        else:
            # 同时清理视频进程及其 FFmpeg 子进程，包括超时和取消。
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        if proc.returncode is None:
            await proc.wait()


def stamp(t):
    return (
        datetime.fromtimestamp(t, UTC).isoformat().replace("+00:00", "Z") if t else None
    )


class Jobs:
    def __init__(self, root, *, gpu=False):
        self.root = root
        self.gpu = gpu
        root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / "jobs.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.execute("""CREATE TABLE IF NOT EXISTS jobs(
            id TEXT PRIMARY KEY, status TEXT, created INTEGER, finished INTEGER,
            options TEXT, metadata TEXT, code TEXT)""")
        self.uploading = None
        self.wake = asyncio.Event()

    def full(self):
        return (
            self.db.execute(
                "SELECT count(*) FROM jobs WHERE status='queued'"
            ).fetchone()[0]
            >= 5
        )

    def enqueue(self, key, options, metadata):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.full():
                return False
            self.db.execute(
                "INSERT INTO jobs VALUES (?, 'queued', ?, NULL, ?, ?, NULL)",
                (key, int(time.time()), json.dumps(options), json.dumps(metadata)),
            )
        self.wake.set()
        return True

    def get(self, key):
        r = self.db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone()
        if not r or (r["finished"] and time.time() >= r["finished"] + TTL):
            return None
        code = r["code"]
        return {
            "id": key,
            "status": r["status"],
            "options": json.loads(r["options"]),
            "created_at": stamp(r["created"]),
            "finished_at": stamp(r["finished"]),
            "expires_at": stamp(r["finished"] + TTL) if r["finished"] else None,
            "result_url": f"/api/v1/jobs/{key}/result"
            if r["status"] == "succeeded"
            else None,
            "error": {"code": code, "message": MESSAGES[code]} if code else None,
        }

    def finish(self, key, code):
        with self.db:
            self.db.execute(
                "UPDATE jobs SET status=?,finished=?,code=? WHERE id=?",
                ("failed" if code else "succeeded", int(time.time()), code, key),
            )
        self.clean()

    def clean(self):
        # 仅管理专用目录下由任务创建的文件，跳过运行中和排队的任务。
        rows = {r["id"]: r for r in self.db.execute("SELECT * FROM jobs")}
        for d in self.root.iterdir():
            if (
                d.name == self.uploading
                or not d.is_dir()
                or d.is_symlink()
                or d.is_junction()
            ):
                continue
            try:
                if str(UUID(d.name)) != d.name:
                    continue
            except ValueError:
                continue
            r = rows.get(d.name)
            if r and not r["finished"]:
                continue
            try:
                for name in ("input.mp4", "result.part.mp4"):
                    (d / name).unlink(missing_ok=True)
                if (
                    r
                    and r["status"] == "succeeded"
                    and time.time() < r["finished"] + TTL
                ):
                    continue
                (d / "result.mp4").unlink(missing_ok=True)
                d.rmdir()
            except OSError:
                continue
        with self.db:
            for key, r in rows.items():
                if (
                    r["finished"]
                    and time.time() >= r["finished"] + TTL
                    and not (self.root / key).exists()
                ):
                    self.db.execute("DELETE FROM jobs WHERE id=?", (key,))

    def recover(self):
        with self.db:
            self.db.execute(
                "UPDATE jobs SET status='failed',code='INTERRUPTED',finished=? WHERE status='running'",
                (int(time.time()),),
            )
        self.clean()

    async def execute(self):
        while True:
            row = self.db.execute(
                "SELECT * FROM jobs WHERE status='queued' ORDER BY rowid LIMIT 1"
            ).fetchone()
            if not row:
                self.wake.clear()
                try:
                    await asyncio.wait_for(self.wake.wait(), 30)
                except TimeoutError:
                    self.clean()
                continue
            key = row["id"]
            with self.db:
                self.db.execute("UPDATE jobs SET status='running' WHERE id=?", (key,))
            start = time.monotonic()
            result = {}
            try:
                result = await run_worker(
                    self.root / key,
                    {
                        "metadata": json.loads(row["metadata"]),
                        "options": json.loads(row["options"]),
                        "gpu": self.gpu,
                    },
                )
                code = result.get("code")
            except asyncio.CancelledError:
                self.finish(key, "INTERRUPTED")
                raise
            except WORKER_ERRORS:
                code = "PROCESSING_FAILED"
            self.finish(key, code)
            if self.gpu and result.get("device") == "CPU":
                logging.getLogger("uvicorn.error").warning(
                    "%s GPU 初始化失败，已回退 CPU", key
                )
            logging.getLogger("uvicorn.error").info(
                "%s %.1fs frames=%s device=%s error=%s",
                key,
                time.monotonic() - start,
                result.get("written"),
                result.get("device", "unknown" if self.gpu else "CPU"),
                code,
            )
