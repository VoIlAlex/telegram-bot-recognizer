import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_bot_stops_without_a_token():
    env = {**os.environ, "TG_TOKEN": ""}
    result = subprocess.run(
        [sys.executable, "run_bot.py"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 1
    assert "TG_TOKEN is not set" in result.stderr
