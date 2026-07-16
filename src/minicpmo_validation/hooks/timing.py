from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def measured_ms(cuda_synchronize: bool = True) -> Iterator[dict[str, float]]:
    torch = None
    if cuda_synchronize:
        try:
            import torch as _torch

            torch = _torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            torch = None
    start = time.perf_counter_ns()
    result: dict[str, float] = {}
    try:
        yield result
    finally:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
        result["elapsed"] = (time.perf_counter_ns() - start) / 1e6
