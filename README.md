# telegram-bot-recognizer

A Telegram bot that names the objects in a photo with YOLOv3.

## Installation

Install [uv](https://docs.astral.sh/uv/) and [Task](https://taskfile.dev/), then:

```
task install
task env
```

`task install` also installs the right version of Python and downloads the
[YOLOv3-SPP model](https://pjreddie.com/darknet/yolo/) into `data/`.
`task env` creates `.env`. Put the token of the bot, from [@BotFather](https://t.me/BotFather), into `TG_TOKEN`.

## Running

```
task dev
```

If you don't want to save images sent to server:

```
task dev -- --delete
```

## Running in Docker

```
task up
task logs
task down
```

The image contains the model. Photos are kept in the volume `images`.

## Development

```
task lint
task test
```

`task --list` shows all tasks.
