from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class PathConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workspace: Path
    model_candidates: list[Path]
    aux_models: dict[str, Path] = Field(default_factory=dict)
    repos: dict[str, Path]
    datasets: dict[str, Path]
    manifests: dict[str, Path]
    outputs: Path
    artifacts: Path
    cache: Path

    def resolve_model(self) -> Path:
        for candidate in self.model_candidates:
            if (candidate / "config.json").is_file():
                return candidate.resolve()
            snapshot = candidate / "snapshots" / "master"
            if (snapshot / "config.json").is_file():
                return snapshot.resolve()
        tried = "\n".join(f"  - {p}" for p in self.model_candidates)
        raise FileNotFoundError(f"MiniCPM-o 4.5 model not found. Tried:\n{tried}")


class StreamConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    input_audio_sample_rate: int = 16000
    output_audio_sample_rate: int = 24000
    decision_interval_ms: int = 1000
    audio_packet_ms: int = 1000
    video_fps: float = 1.0
    visual_token_budget: int | None = None
    full_visual_tokens: bool = False
    strict_causal: bool = True
    frame_sampling: str = "bin_center_before_boundary"
    pad_final_audio_chunk: bool = True
    modality: str = "av"

    @model_validator(mode="after")
    def validate_stream(self) -> StreamConfig:
        if self.audio_packet_ms <= 0 or self.decision_interval_ms <= 0:
            raise ValueError("audio_packet_ms and decision_interval_ms must be positive")
        if self.video_fps <= 0:
            raise ValueError("video_fps must be positive")
        if self.strict_causal is not True:
            raise ValueError("Primary protocol requires strict_causal=true")
        if self.modality not in {"av", "a_only", "v_only"}:
            raise ValueError("modality must be av, a_only, or v_only")
        if self.visual_token_budget is not None and self.visual_token_budget <= 0:
            raise ValueError("visual_token_budget must be positive or null")
        return self


class ResolvedConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    experiment_id: str
    description: str = ""
    group: str = "A"
    mode: str = "inference"
    role: str | None = None
    parent: str | None = None
    teacher: str | None = None
    trainable_scope: str | None = None
    objectives: dict[str, float] = Field(default_factory=dict)
    components: dict[str, dict[str, Any]] = Field(default_factory=dict)
    stream: StreamConfig
    protocol_version: str
    benchmark: dict[str, Any]
    reproducibility: dict[str, Any]
    runtime: dict[str, Any]
    metrics: dict[str, Any]
    safety: dict[str, Any]
    paths: PathConfig
    config_hash: str
    source_files: list[str]


def read_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {p}")
    return data


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = deepcopy(dict(base))
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _expand_scalar(value: str, env: Mapping[str, str]) -> str:
    missing: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in env:
            missing.add(name)
            return match.group(0)
        return env[name]

    out = _ENV_RE.sub(replace, value)
    if missing:
        raise KeyError(f"Undefined environment variables in configuration: {sorted(missing)}")
    return os.path.expanduser(out)


def expand_env(value: Any, env: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return _expand_scalar(value, env)
    if isinstance(value, list):
        return [expand_env(x, env) for x in value]
    if isinstance(value, dict):
        return {k: expand_env(v, env) for k, v in value.items()}
    return value


def canonical_hash(data: Mapping[str, Any]) -> str:
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_paths(path: str | Path) -> PathConfig:
    raw = read_yaml(path)
    env = dict(os.environ)
    raw = expand_env(raw, env)
    return PathConfig.model_validate(raw)


def resolve_experiment(
    protocol_path: str | Path,
    experiment_path: str | Path,
    paths_path: str | Path,
    backend_override: str | None = None,
) -> ResolvedConfig:
    protocol_p = Path(protocol_path).resolve()
    experiment_p = Path(experiment_path).resolve()
    paths_p = Path(paths_path).resolve()

    paths = load_paths(paths_p)
    env = dict(os.environ)
    env.update(
        {
            "WORKSPACE": str(paths.workspace),
            "OUTPUTS": str(paths.outputs),
            "ARTIFACTS": str(paths.artifacts),
            "CACHE": str(paths.cache),
        }
    )
    merged = deep_merge(read_yaml(protocol_p), read_yaml(experiment_p))
    merged = expand_env(merged, env)
    if backend_override:
        merged.setdefault("runtime", {})["backend"] = backend_override
    merged["paths"] = paths.model_dump(mode="python")
    merged["source_files"] = [str(protocol_p), str(experiment_p), str(paths_p)]
    hash_input = deepcopy(merged)
    hash_input.pop("source_files", None)
    merged["config_hash"] = canonical_hash(hash_input)
    return ResolvedConfig.model_validate(merged)


def load_suite(path: str | Path) -> dict[str, Any]:
    suite_path = Path(path).resolve()
    suite = read_yaml(suite_path)
    suite["_suite_path"] = str(suite_path)
    return suite
