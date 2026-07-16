from __future__ import annotations

import base64
import contextlib
import importlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..components import ComponentManager
from ..hooks.activation_capture import ActivationCapture
from ..hooks.timing import measured_ms
from ..schemas import BackendStepResult, ManifestRecord
from .base import StreamingBackend


class MiniCPMOBackend(StreamingBackend):
    """Thin adapter around the official MiniCPM-o-Demo UnifiedProcessor API."""

    def __init__(self, config: Any) -> None:
        self.config = config
        self.model_path = config.paths.resolve_model()
        self.demo_repo = config.paths.repos["minicpmo_demo"]
        self.processor: Any | None = None
        self.model: Any | None = None
        self.duplex: Any | None = None
        self.capture: ActivationCapture | None = None
        self.components: ComponentManager | None = None
        self.record: ManifestRecord | None = None
        self._loaded = False
        self._metadata: dict[str, Any] = {}

    def _import_unified_processor(self) -> Any:
        if not self.demo_repo.is_dir():
            raise FileNotFoundError(
                f"MiniCPM-o-Demo not found: {self.demo_repo}. Run download/download_repos.sh"
            )
        repo = str(self.demo_repo.resolve())
        if repo not in sys.path:
            sys.path.insert(0, repo)
        module = importlib.import_module("core.processors.unified")
        return module.UnifiedProcessor

    def _resolve_ref_audio(self) -> Path:
        explicit = self.config.runtime.get("ref_audio")
        candidates = []
        if explicit:
            candidates.append(Path(explicit))
        candidates.extend(
            [
                self.model_path / "assets" / "HT_ref_audio.wav",
                self.model_path / "assets" / "ref_audio" / "ref_minicpm_signature.wav",
                self.demo_repo / "assets" / "HT_ref_audio.wav",
            ]
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"Reference audio not found. Tried: {candidates}")

    def load(self) -> None:
        UnifiedProcessor = self._import_unified_processor()
        ref_audio = self._resolve_ref_audio()
        runtime = self.config.runtime
        kwargs = {
            "model_path": str(self.model_path),
            "ref_audio_path": str(ref_audio),
            "attn_implementation": runtime["attn_implementation"],
        }
        signature = inspect.signature(UnifiedProcessor)
        kwargs = {k: v for k, v in kwargs.items() if k in signature.parameters}
        self.processor = UnifiedProcessor(**kwargs)
        self.model = self.processor.model
        self.capture = ActivationCapture(
            topk=int(runtime["capture"].get("logits_topk", 256)),
            enabled=runtime["capture"].get("hidden_states") != "off",
        )
        self.capture.install(
            self.model,
            fail_on_missing=bool(runtime.get("fail_fast", {}).get("missing_hook", True)),
        )
        self.components = ComponentManager(self.config.components, self.config.paths.artifacts)
        self.components.install(self.model)
        self._loaded = True
        self._metadata = {
            "backend": "minicpmo",
            "model_path": str(self.model_path),
            "demo_repo": str(self.demo_repo),
            "capture_modules": self.capture.resolved_modules,
        }

    def _set_if_present(self, obj: Any, name: str, value: Any) -> bool:
        if obj is not None and hasattr(obj, name):
            setattr(obj, name, value)
            return True
        return False

    def _configure_streaming_chunk(self, packet_ms: int) -> dict[str, Any]:
        if self.model is None or self.duplex is None:
            raise RuntimeError("Duplex session is not initialized")
        first_ms = packet_ms + 35
        changed: list[str] = []
        targets = [
            ("model", self.model),
            ("capability", getattr(self.model, "duplex", None)),
            ("facade", self.duplex),
            ("decoder", getattr(getattr(self.model, "duplex", None), "decoder", None)),
        ]
        for label, obj in targets:
            if self._set_if_present(obj, "CHUNK_MS", packet_ms):
                changed.append(f"{label}.CHUNK_MS")
            if self._set_if_present(obj, "FIRST_CHUNK_MS", first_ms):
                changed.append(f"{label}.FIRST_CHUNK_MS")
        processor_obj = getattr(self.model, "processor", None)
        setter = getattr(processor_obj, "set_streaming_mode", None)
        if callable(setter):
            sig = inspect.signature(setter)
            candidate = {
                "mode": "exact",
                "chunk_ms": packet_ms,
                "first_chunk_ms": first_ms,
                "use_audio_streaming": True,
            }
            kwargs = {k: v for k, v in candidate.items() if k in sig.parameters}
            setter(**kwargs)
            changed.append(f"model.processor.set_streaming_mode({sorted(kwargs)})")
        if packet_ms != 1000 and not changed:
            raise RuntimeError(
                "The installed upstream MiniCPM-o-Demo exposes no configurable chunk fields. "
                "Run tools/inspect_upstream.py and use the recorded upstream revision."
            )
        return {"packet_ms": packet_ms, "changed": changed}

    def _configure_window_and_generation(self) -> dict[str, Any]:
        if self.duplex is None or self.model is None:
            raise RuntimeError("Duplex session is not initialized")
        capability = getattr(self.model, "duplex", None)
        window = self.config.runtime["sliding_window"]
        decoder = getattr(capability, "decoder", None)
        if decoder is not None and hasattr(decoder, "set_window_config"):
            try:
                utils = importlib.import_module("MiniCPMO45.utils")
                window_config = utils.DuplexWindowConfig(
                    sliding_window_mode=window["mode"],
                    basic_window_high_tokens=int(window["high_tokens"]),
                    basic_window_low_tokens=int(window["low_tokens"]),
                )
                decoder.set_window_config(window_config)
                decoder.set_window_enabled(window["mode"] != "off")
            except Exception as exc:
                raise RuntimeError("Failed to configure the official sliding window") from exc

        generation = self.config.runtime["generation"]
        packet_ms = int(self.config.stream.audio_packet_ms)
        force_duration_ms = int(generation.get("force_listen_duration_ms", 3000))
        force_listen_count = max(0, int(np.ceil(force_duration_ms / packet_ms)))
        rate = float(generation.get("max_speak_tokens_per_second", 20.0))
        max_tokens_per_chunk = max(1, int(round(rate * packet_ms / 1000.0)))
        cfg = getattr(self.duplex, "config", None)
        if cfg is None:
            raise RuntimeError("Official DuplexView exposes no config object")
        direct = [
            "decode_mode",
            "temperature",
            "top_k",
            "top_p",
            "text_repetition_penalty",
            "text_repetition_window_size",
            "listen_prob_scale",
            "listen_top_k",
            "length_penalty",
        ]
        applied: dict[str, Any] = {}
        for key in direct:
            if key in generation and hasattr(cfg, key):
                setattr(cfg, key, generation[key])
                applied[key] = generation[key]
        if hasattr(cfg, "force_listen_count"):
            cfg.force_listen_count = force_listen_count
            applied["force_listen_count"] = force_listen_count
        if hasattr(cfg, "max_new_speak_tokens_per_chunk"):
            cfg.max_new_speak_tokens_per_chunk = max_tokens_per_chunk
            applied["max_new_speak_tokens_per_chunk"] = max_tokens_per_chunk
        # The upstream DuplexView forwards most fields from cfg, while these two
        # budgets are consumed directly by DuplexCapability in current revisions.
        if capability is not None:
            if hasattr(capability, "force_listen_count"):
                capability.force_listen_count = force_listen_count
            if hasattr(capability, "max_new_speak_tokens_per_chunk"):
                capability.max_new_speak_tokens_per_chunk = max_tokens_per_chunk
        applied["force_listen_duration_ms"] = force_duration_ms
        applied["max_speak_tokens_per_second"] = rate
        applied["packet_ms"] = packet_ms
        return {"generation": applied, "sliding_window": dict(window)}

    def start_sample(self, record: ManifestRecord, annotation: Any) -> None:
        if not self._loaded:
            raise RuntimeError("Backend not loaded")
        assert self.processor is not None
        self.record = record
        self.components.reset()
        self.duplex = self.processor.set_duplex_mode()
        self.components.on_session_start(self.model)
        chunk_report = self._configure_streaming_chunk(int(self.config.stream.audio_packet_ms))
        generation_report = self._configure_window_and_generation()
        ref_audio = self._resolve_ref_audio()
        prepare_kwargs = {
            "system_prompt_text": self.config.runtime["system_prompt"],
            "ref_audio_path": str(ref_audio),
            "prompt_wav_path": str(ref_audio),
        }
        signature = inspect.signature(self.duplex.prepare)
        prepare_kwargs = {k: v for k, v in prepare_kwargs.items() if k in signature.parameters}
        self.duplex.prepare(**prepare_kwargs)
        self._metadata["chunk_configuration"] = chunk_report
        self._metadata["effective_runtime"] = generation_report

    def _kv_length(self) -> int | None:
        try:
            return int(self.model.duplex.decoder.get_cache_length())
        except Exception:
            return None

    def _gpu_memory(self) -> dict[str, int]:
        try:
            import torch

            if torch.cuda.is_available():
                return {
                    "allocated": int(torch.cuda.memory_allocated()),
                    "reserved": int(torch.cuda.memory_reserved()),
                    "max_allocated": int(torch.cuda.max_memory_allocated()),
                }
        except ImportError:
            pass
        return {}

    def step(
        self,
        audio: np.ndarray,
        frames: list[Image.Image],
        prefix_start_s: float,
        prefix_end_s: float,
        interrupt: bool = False,
    ) -> BackendStepResult:
        if self.duplex is None or self.components is None or self.capture is None:
            raise RuntimeError("Sample session is not prepared")
        self.components.before_step(frames, audio, interrupt=interrupt)
        sync = bool(self.config.runtime["timing"].get("cuda_synchronize", True))
        with measured_ms(sync) as prefill_timer:
            prefill_result = self.duplex.prefill(
                audio_waveform=audio,
                frame_list=frames or None,
                max_slice_nums=int(self.config.runtime["max_slice_nums"]),
            )
        with measured_ms(sync) as generate_timer:
            result = self.duplex.generate()
        with measured_ms(sync) as finalize_timer:
            self.duplex.finalize()
        snapshot = self.capture.pop()
        audio_waveform = None
        audio_data = getattr(result, "audio_data", None)
        is_listen = bool(getattr(result, "is_listen", True))
        if not is_listen and audio_data:
            raw = base64.b64decode(audio_data)
            audio_waveform = np.frombuffer(raw, dtype=np.float32).copy()
        kv_length = self._kv_length()
        self.components.after_step(kv_length)
        cost = {
            "prefill_wall_ms": prefill_timer["elapsed"],
            "generate_wall_ms": generate_timer["elapsed"],
            "finalize_wall_ms": finalize_timer["elapsed"],
        }
        if isinstance(prefill_result, dict):
            for key, value in prefill_result.items():
                if isinstance(value, int | float):
                    cost[f"upstream_prefill_{key}"] = float(value)
        for attr in ["cost_llm_ms", "cost_tts_ms", "cost_token2wav_ms", "cost_all_ms"]:
            value = getattr(result, attr, None)
            if isinstance(value, int | float):
                cost[attr] = float(value)
        return BackendStepResult(
            is_listen=is_listen,
            text=str(getattr(result, "text", "") or ""),
            end_of_turn=bool(getattr(result, "end_of_turn", False)),
            audio_waveform=audio_waveform,
            current_time=getattr(result, "current_time", prefix_end_s),
            kv_cache_length=kv_length,
            cost=cost,
            hidden_state=snapshot.hidden_state,
            logits_topk_indices=snapshot.logits_topk_indices,
            logits_topk_values=snapshot.logits_topk_values,
            av_token_count=snapshot.av_token_count,
            component_events=self.components.events(),
            gpu_memory=self._gpu_memory(),
        )

    def end_sample(self) -> None:
        if self.duplex is not None:
            try:
                self.duplex.stop()
            finally:
                self.duplex = None
        self.record = None

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.end_sample()
        if self.components is not None:
            self.components.close()
        if self.capture is not None:
            self.capture.close()
        self._loaded = False

    def metadata(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._metadata, default=str))
