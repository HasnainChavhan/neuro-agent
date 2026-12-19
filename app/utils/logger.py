"""
NeuroAgent — Structured Logging Utility
JSON-formatted logs compatible with CloudWatch, Datadog, and Grafana Loki.
"""
from __future__ import annotations

import logging
import sys
from typing import Any

from pythonjsonlogger import jsonlogger


class NeuroAgentLogger:
    """Factory that creates named JSON loggers with context binding."""

    _instances: dict[str, logging.Logger] = {}

    @classmethod
    def get(cls, name: str, level: str = "INFO") -> logging.Logger:
        if name in cls._instances:
            return cls._instances[name]

        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))

        if not logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = jsonlogger.JsonFormatter(
                fmt="%(asctime)s %(name)s %(levelname)s %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.propagate = False

        cls._instances[name] = logger
        return logger


_RESERVED = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


class BoundLogger:
    """Accept structured keyword fields without forwarding them to Logger._log."""

    def __init__(self, base: logging.Logger | BoundLogger, **context: Any):
        if isinstance(base, BoundLogger):
            self._logger = base._logger
            self._context = {**base._context, **context}
        else:
            self._logger = base
            self._context = context

    def _write(self, level: int, msg: str, *args: Any, **kwargs: Any) -> None:
        options = {key: kwargs.pop(key) for key in ("exc_info", "stack_info", "stacklevel") if key in kwargs}
        extra = {**self._context, **kwargs.pop("extra", {}), **kwargs}
        safe = {("context_" + key if key in _RESERVED else key): value for key, value in extra.items()}
        self._logger.log(level, msg, *args, extra=safe, **options)

    def info(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._write(logging.INFO, msg, *args, **kwargs)

    def warning(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._write(logging.WARNING, msg, *args, **kwargs)

    def error(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._write(logging.ERROR, msg, *args, **kwargs)

    def debug(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._write(logging.DEBUG, msg, *args, **kwargs)

    def exception(self, msg: str, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("exc_info", True)
        self._write(logging.ERROR, msg, *args, **kwargs)

    def bind(self, **extra: Any) -> BoundLogger:
        return BoundLogger(self, **extra)


def get_logger(name: str, level: str = "INFO") -> BoundLogger:
    return BoundLogger(NeuroAgentLogger.get(name, level))
