from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ManifestRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    ordinal: int
    sample_id: str
    subset: Literal["1q1a", "1q1a_math", "1qna"]
    video_path: str
    annotation_path: str
    scene_type: str | None = None
    video_sha256: str | None = None
    annotation_sha256: str | None = None
    video_bytes: int | None = None

    def resolve(self, dataset_root: Path) -> tuple[Path, Path]:
        return dataset_root / self.video_path, dataset_root / self.annotation_path


class StepTrace(BaseModel):
    model_config = ConfigDict(extra="allow")

    experiment_id: str
    sample_id: str
    step_index: int
    physical_prefix_start_s: float
    physical_prefix_end_s: float
    audio_packet_ms: int
    video_fps: float
    input_modality: str = "av"
    frame_timestamps_s: list[float] = Field(default_factory=list)
    is_listen: bool
    text: str = ""
    end_of_turn: bool = False
    audio_samples: int = 0
    kv_cache_length: int | None = None
    av_token_count: int | None = None
    vision_encoder_calls: int | None = None
    feature_reused: bool | None = None
    latency_ms: dict[str, float] = Field(default_factory=dict)
    memory_bytes: dict[str, int] = Field(default_factory=dict)
    component_events: list[dict[str, Any]] = Field(default_factory=list)
    capture_path: str | None = None


class SampleSummary(BaseModel):
    model_config = ConfigDict(extra="allow")

    experiment_id: str
    sample_id: str
    video_path: str
    output_dir: str
    duration_s: float
    num_steps: int
    first_speak_s: float | None = None
    total_wall_s: float
    realtime_factor: float
    peak_gpu_memory_bytes: int | None = None
    status: Literal["ok", "failed", "probe_only"] = "ok"
    error: str | None = None


class BackendStepResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    is_listen: bool
    text: str = ""
    end_of_turn: bool = False
    audio_waveform: Any | None = None
    current_time: float | None = None
    kv_cache_length: int | None = None
    cost: dict[str, float] = Field(default_factory=dict)
    hidden_state: Any | None = None
    logits_topk_indices: Any | None = None
    logits_topk_values: Any | None = None
    av_token_count: int | None = None
    component_events: list[dict[str, Any]] = Field(default_factory=list)
