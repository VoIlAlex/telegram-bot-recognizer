FROM python:3.14-slim-trixie

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends wget && rm -rf /var/lib/apt/lists/*
COPY data ./data
COPY install.sh .
RUN sh install.sh

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev
ENV PATH="/app/.venv/bin:$PATH"
COPY run_bot.py .
COPY yolo_coco_net.py .
