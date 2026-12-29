FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}" \
    HOTSPOT_DATA=/data

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg fonts-noto-cjk libglib2.0-0 libgomp1 ocl-icd-libopencl1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /etc/OpenCL/vendors \
    && echo libnvidia-opencl.so.1 > /etc/OpenCL/vendors/nvidia.icd \
    && groupadd --gid 10001 hotspot \
    && useradd --uid 10001 --gid hotspot --create-home hotspot \
    && install -d -o hotspot -g hotspot /data

WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra gpu --no-install-project --no-cache

COPY *.py hotspot.cl ./
COPY models/ ./models/

USER hotspot
RUN ffprobe -version > /dev/null \
    && ffmpeg -hide_banner -encoders | grep -q ' libx264 ' \
    && python -c "import api, main, gpu, video_worker; main.label('红框主热点', 900)"

EXPOSE 8080
ENTRYPOINT ["python", "api.py", "--host", "0.0.0.0", "--port", "8080"]
