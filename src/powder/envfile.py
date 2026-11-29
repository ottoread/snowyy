"""Load secrets from a local, git-ignored `.env` file at the project root.

Used for POWDER_DISCORD_WEBHOOK: anyone with the webhook URL can post to the channel, so
it must never be committed. Variables already set in the environment take precedence.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_ENV = Path(__file__).resolve().parents[2] / ".env"


def load(path: Path = DEFAULT_ENV) -> None:
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip().removeprefix("export ").strip(), value.strip().strip("\"'")
        os.environ.setdefault(key, value)
