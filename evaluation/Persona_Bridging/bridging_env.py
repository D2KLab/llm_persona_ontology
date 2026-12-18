"""Read the simple KEY=VALUE configuration used by bridging CLI commands."""

from __future__ import annotations

import re
from pathlib import Path


DEFAULT_ENV = Path(__file__).resolve().parent.parent / ".env"


def read_env(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise ValueError(f"Environment file does not exist: {path}")
    settings = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"Invalid .env entry on line {number} of {path}")
        key, value = (part.strip() for part in line.split("=", 1))
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key):
            raise ValueError(f"Invalid .env key on line {number} of {path}")
        if value.startswith(('"', "'")) and value.endswith(value[0]):
            value = value[1:-1]
        settings[key] = value
    return settings
