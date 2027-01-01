# syntax=docker/dockerfile:1
FROM python:3.14-slim-trixie

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# First the labels: ADD --chmod would create the folder with the mode of the file
COPY data/coco.names data/
# The YOLOv3-SPP model, 252 MB. The checksums stop the build when a file changes.
ADD --chmod=644 --checksum=sha256:87a1e8c85c763316f34e428f2295e1db9ed4abcec59dd9544f8052f50de327b4 \
    https://pjreddie.com/media/files/yolov3-spp.weights data/yolov3.weights
ADD --chmod=644 --checksum=sha256:7a4ec2d7427340fb12059f2b0ef76d6fcfcac132cc287cbbf0be5e3abaa856fd \
    https://raw.githubusercontent.com/pjreddie/darknet/f6afaabcdf85f77e7aff2ec55c020c0e297c77f9/cfg/yolov3-spp.cfg data/yolov3.cfg

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev
COPY run_bot.py yolo_coco_net.py ./

# Photos are stored here. A new volume takes over the owner of the folder.
RUN install -d -o 10001 -g 10001 images
USER 10001:10001

# The bot stops at once on Ctrl+C, it has no handler for SIGTERM
STOPSIGNAL SIGINT
CMD ["python", "run_bot.py"]
