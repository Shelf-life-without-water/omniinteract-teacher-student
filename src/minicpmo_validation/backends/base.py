from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from PIL import Image

from ..schemas import BackendStepResult, ManifestRecord


class StreamingBackend(ABC):
    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def start_sample(self, record: ManifestRecord, annotation: Any) -> None: ...

    @abstractmethod
    def step(
        self,
        audio: np.ndarray,
        frames: list[Image.Image],
        prefix_start_s: float,
        prefix_end_s: float,
        interrupt: bool = False,
    ) -> BackendStepResult: ...

    @abstractmethod
    def end_sample(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    def metadata(self) -> dict[str, Any]:
        return {}
