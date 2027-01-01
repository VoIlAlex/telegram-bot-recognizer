# telegram-bot-recognizer

## Installation

First of all install [uv](https://docs.astral.sh/uv/). It also installs the right version of Python.

#### Auto-installation

```
uv sync
sh install.sh
```

#### Manual installation

1. Install python dependencies:

```
uv sync
```

2. To run this bot you should download weights and configuration file at [darknet](https://pjreddie.com/darknet/yolo/).

Place this file as `data/yolov3.cfg` - [configuration file](https://github.com/pjreddie/darknet/blob/master/cfg/yolov3-spp.cfg)
Place this file as `data/yolov3.weights` - [weights file](https://pjreddie.com/media/files/yolov3-spp.weights)

## Running

The bot reads its token from the environment variable `TG_TOKEN`. Copy `.env.example` to `.env`, fill it in, and load it
before the start:

```
cp .env.example .env
set -a; . ./.env; set +a
uv run python run_bot.py
```

If you don't want to save images sent to server:

```
uv run python run_bot.py --delete
```

## Running in Docker

Put the token in `.env` and run:

```
docker compose up -d --build
```

The image contains the model. Photos are kept in the volume `images`.

## Development

```
uv run ruff check .
uv run pytest
```
