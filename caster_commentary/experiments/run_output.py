"""Name experiment directories and configure run logging."""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def slugify(value: str) -> str:
    value = value.strip().replace("\\", "/")
    value = value.rstrip("/")
    value = value.split("/")[-1] or "root"
    value = re.sub(r"[^a-zA-Z0-9._-]+", "-", value)
    value = re.sub(r"-+", "-", value).strip("-")
    return value or "item"


def timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")
