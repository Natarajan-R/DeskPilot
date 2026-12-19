"""Safe loader for persistent user memory stored in memory.md."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_MEMORY_PATH = Path("memory.md")


def load_memory(memory_path: str | Path | None = None) -> str:
    """Read memory.md safely as UTF-8 context text.

    Returns an empty string when the file does not exist or is not a regular file.
    """
    raw_path = memory_path if memory_path is not None else os.getenv("DESKPILOT_MEMORY_PATH")
    path = Path(raw_path) if raw_path is not None else DEFAULT_MEMORY_PATH
    if not path.exists() or not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""

