# telegram-bot-recognizer

A Telegram bot: a user sends a photo, the bot answers with the name of the object it is most sure about. Detection runs in
the same process, on the CPU, with YOLOv3-SPP (80 COCO classes) through the DNN module of OpenCV.

## Layout

- `run_bot.py`: the bot: token, message handlers, reply phrases (ten levels of confidence).
- `yolo_coco_net.py`: `YoloCocoNet`, loads the model from a folder and returns boxes, confidences and class ids.
- `data/coco.names`: class names. `data/yolov3.weights` and `data/yolov3.cfg` are downloaded, not in git.
- `images/<user id>/`: photos the bot received (git-ignored; a volume in Docker).
- `tests/`: a smoke test for the settings. It needs neither the model nor Telegram.

## Commands

- `task install`: dependencies (uv) and the model, 252 MB, checked by SHA-256. `task env`: creates `.env`.
- `task dev`: run the bot. `task dev -- --delete`: remove each photo after the reply.
- `task test`, `task lint`, `task fmt`. Run lint and test before a commit.
- `task up`, `task logs`, `task down`: the same bot in Docker.

## Settings

`TG_TOKEN`, the token from @BotFather, is the only one and is required. `task` and docker compose read it from `.env`.
A new variable goes into `.env.example` and, for Docker, under `environment` in `docker-compose.yml`.

## Traps

- OpenCV must stay below 5: version 5 has no `cv2.dnn.readNetFromDarknet`.
- Keep `enableWinograd(False)` in `yolo_coco_net.py`. Without it one photo takes more than 1.5 GB of memory instead of
  about 0.6 GB.
- The model URLs and checksums are in both `Dockerfile` and `Taskfile.yml`. Change them together.
- `import run_bot` reads the token and loads the model. Code that should be testable alone belongs in another module.
- Telegram gives updates to one running copy per token. Do not start the bot with the production token on a laptop, and do
  not run two replicas.
- The bot removes the webhook of its token at the start.

## Deployment

`docker-compose.yml`: one service, no port, no domain, no database. It needs outbound access to `api.telegram.org` and about
0.7 GB of memory. It polls all the time, so it must not be put to sleep when there is no incoming traffic. The build
downloads the model from pjreddie.com.
