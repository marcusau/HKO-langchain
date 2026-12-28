"""Shared terminal logging for the weather assistant."""

import logging
import sys
from time import perf_counter

import structlog

from config import settings


def configure_logging(level: int | None = None) -> None:
    """Configure structlog once at startup, leaving stdout for streamed answers."""
    if level is None:
        level = logging.getLevelNamesMapping()[settings.logging.level]

    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(level),
        processors=[
            structlog.contextvars.merge_contextvars,  # 新增
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.dev.ConsoleRenderer(
                colors=sys.stderr.isatty(),
                # Rich tracebacks print local variables, which would leak the question text.
                exception_formatter=structlog.dev.plain_traceback,
            ),
        ],
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    )


class Timer:
    """Measure elapsed time from creation for one operation."""

    def __init__(self) -> None:
        self._start = perf_counter()

    def elapsed_ms(self) -> float:
        return round((perf_counter() - self._start) * 1000, 2)
