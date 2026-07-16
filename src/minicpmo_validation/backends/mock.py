from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
from PIL import Image

from ..schemas import BackendStepResult, ManifestRecord
from .base import StreamingBackend


class MockBackend(StreamingBackend):
    """Deterministic CPU backend used by CI; it exercises the complete artifact path."""

    def __init__(self, config: Any) -> None:
        self.config = config
        self.record: ManifestRecord | None = None
        self.step_index = 0
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def start_sample(self, record: ManifestRecord, annotation: Any) -> None:
        if not self.loaded:
            raise RuntimeError("Mock backend is not loaded")
        self.record = record
        self.step_index = 0

    def step(
        self,
        audio: np.ndarray,
        frames: list[Image.Image],
        prefix_start_s: float,
        prefix_end_s: float,
        interrupt: bool = False,
    ) -> BackendStepResult:
        assert self.record is not None
        key = f"{self.config.experiment_id}|{self.record.sample_id}|{self.step_index}|{self.config.reproducibility['seed']}"
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % (2**32)
        rng = np.random.default_rng(seed)
        # A stable trigger pattern allows comparison tests without pretending to be a model score.
        speak = self.step_index > 0 and self.step_index % 5 == 2 and not interrupt
        text = f"mock-{self.record.sample_id}-{self.step_index}" if speak else ""
        waveform = None
        if speak:
            sr = int(self.config.stream.output_audio_sample_rate)
            t = np.arange(sr * self.config.stream.audio_packet_ms // 1000) / sr
            waveform = (0.02 * np.sin(2 * math.pi * 220 * t)).astype(np.float32)
        try:
            import torch

            hidden = torch.from_numpy(rng.standard_normal((1, 32), dtype=np.float32))
            logits = torch.from_numpy(rng.standard_normal((1, 64), dtype=np.float32))
            values, indices = logits.topk(min(16, logits.shape[-1]), dim=-1)
        except ImportError:
            hidden = rng.standard_normal((1, 32), dtype=np.float32)
            values = rng.standard_normal((1, 16), dtype=np.float32)
            indices = np.arange(16, dtype=np.int64)[None, :]
        self.step_index += 1
        return BackendStepResult(
            is_listen=not speak,
            text=text,
            end_of_turn=False,
            audio_waveform=waveform,
            current_time=prefix_end_s,
            kv_cache_length=self.step_index * 8,
            cost={"prefill_ms": 1.0, "generate_ms": 2.0, "finalize_ms": 0.2},
            hidden_state=hidden,
            logits_topk_indices=indices,
            logits_topk_values=values,
            av_token_count=self.config.stream.visual_token_budget or len(frames) * 64,
            component_events=[],
        )

    def end_sample(self) -> None:
        self.record = None

    def close(self) -> None:
        self.loaded = False

    def metadata(self) -> dict[str, Any]:
        return {"backend": "mock", "warning": "Not a model-quality result"}
