from __future__ import annotations

from typing import Any

from .base import StreamingBackend
from .minicpmo import MiniCPMOBackend
from .mock import MockBackend


def create_backend(config: Any) -> StreamingBackend:
    name = config.runtime["backend"]
    if name == "mock":
        return MockBackend(config)
    if name == "minicpmo":
        return MiniCPMOBackend(config)
    raise ValueError(f"Unknown backend: {name}")


__all__ = ["StreamingBackend", "create_backend", "MiniCPMOBackend", "MockBackend"]
