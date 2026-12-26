"""Create validation outputs without overwriting earlier attempts."""

from pathlib import Path
from typing import TextIO


def open_new_validation_file(path: Path) -> TextIO:
    """Claim the requested name or a numbered sibling using exclusive creation."""
    candidate = path
    attempt = 0
    while True:
        try:
            return candidate.open("x", encoding="utf-8")
        except FileExistsError:
            # Reports read JSONL files in lexical order. Keep retries in order
            # after the original (e.g. add.jsonl, add_0001.jsonl, add_0002.jsonl).
            attempt += 1
            candidate = path.with_name(f"{path.stem}_{attempt:04d}{path.suffix}")
