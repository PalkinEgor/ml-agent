"""Colored stderr logging shared by solution.py and local runner scripts."""

from __future__ import annotations

import logging
import os
import sys


_LEVEL_COLOR = {
    logging.DEBUG: "\033[36m",  # cyan
    logging.INFO: "\033[32m",  # green
    logging.WARNING: "\033[33m",  # yellow
    logging.ERROR: "\033[31m",  # red
    logging.CRITICAL: "\033[1;35m",  # bold magenta
}
_NAME_COLOR = "\033[34m"  # blue
_RESET = "\033[0m"
_DIM = "\033[2m"


class ColorFormatter(logging.Formatter):
    def __init__(self, fmt: str, *, use_color: bool | None = None) -> None:
        super().__init__(fmt)
        if use_color is None:
            use_color = sys.stderr.isatty() and os.environ.get("NO_COLOR") is None
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        if not self.use_color:
            return message
        level = f"{record.levelname:<7}"
        level_color = _LEVEL_COLOR.get(record.levelno, "")
        colored = message.replace(level, f"{level_color}{level}{_RESET}", 1)
        name = record.name
        token = f"| {name} |"
        if token in colored:
            colored = colored.replace(token, f"| {_NAME_COLOR}{name}{_RESET} |", 1)
        if " | " in colored:
            ts, rest = colored.split(" | ", 1)
            colored = f"{_DIM}{ts}{_RESET} | {rest}"
        return colored


def setup_logging(*, level: int = logging.INFO, force: bool = False) -> None:
    root = logging.getLogger()
    if force:
        for existing in list(root.handlers):
            root.removeHandler(existing)
            existing.close()
    elif root.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        ColorFormatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    )
    root.addHandler(handler)
    root.setLevel(level)
