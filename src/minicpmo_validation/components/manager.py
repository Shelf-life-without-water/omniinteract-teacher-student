from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .c3_fixed_k import FixedKHook
from .c4_feature_reuse import FeatureReuseController
from .c5_plan import PlanSlotHook, load_plan_module
from .c6_continuation import load_continuation_module
from .residual_adapter import ResidualAdapterHook
from .s1_prefix_reuse import PrefixReuseAudit
from .s2_state_switch import StateSwitchHook


class ComponentManager:
    """Install one experiment's isolated components and expose auditable events.

    Every runtime component is opt-in. Artifact-backed components fail closed when the
    declared artifact is absent, which prevents accidentally reporting an untrained
    slot/adapter configuration under a trained experiment name.
    """

    def __init__(self, config: dict[str, dict[str, Any]], artifacts_root: Path) -> None:
        self.config = config
        self.artifacts_root = artifacts_root
        self.c3: FixedKHook | None = None
        self.c4: FeatureReuseController | None = None
        self.c5: PlanSlotHook | None = None
        self.c6: PlanSlotHook | None = None
        self.s1: PrefixReuseAudit | None = None
        self.s2: StateSwitchHook | None = None
        self.adapter: ResidualAdapterHook | None = None
        self._objects: list[Any] = []

    @staticmethod
    def _artifact(config: dict[str, Any], key: str = "artifact") -> Path:
        value = config.get(key)
        if not value:
            raise ValueError(
                f"Enabled artifact-backed component is missing '{key}'. "
                "Train/calibrate it first and use the generated inference YAML."
            )
        return Path(str(value)).expanduser()

    def install(self, model: Any) -> None:
        adapter_cfg = self.config.get("residual_adapter", {})
        if adapter_cfg.get("enabled"):
            self.adapter = ResidualAdapterHook(self._artifact(adapter_cfg))
            self.adapter.install(model)
            self._objects.append(self.adapter)

        c3 = self.config.get("c3_fixed_k", {})
        if c3.get("enabled"):
            self.c3 = FixedKHook(k=int(c3["k"]), method=str(c3.get("method", "uniform_merge")))
            self.c3.install(model)
            self._objects.append(self.c3)

        c4 = self.config.get("c4_feature_reuse", {})
        if c4.get("enabled"):
            self.c4 = FeatureReuseController(
                gate=str(c4.get("gate", "visual")),
                visual_similarity_threshold=float(c4.get("visual_similarity_threshold", 0.985)),
                audio_change_threshold=float(c4.get("audio_change_threshold", 0.08)),
                max_consecutive_reuse=int(c4.get("max_consecutive_reuse", 3)),
            )
            self.c4.install(model)
            self._objects.append(self.c4)

        c5 = self.config.get("c5_plan", {})
        if c5.get("enabled"):
            module = load_plan_module(self._artifact(c5))
            self.c5 = PlanSlotHook(module, component_name="c5_plan")
            self.c5.install(model, layer_path=str(c5.get("layer", "llm.model.layers.-1")))
            self._objects.append(self.c5)

        c6 = self.config.get("c6_continuation", {})
        if c6.get("enabled"):
            module = load_continuation_module(self._artifact(c6))
            self.c6 = PlanSlotHook(module, component_name="c6_continuation")
            self.c6.install(model, layer_path=str(c6.get("layer", "llm.model.layers.-1")))
            self._objects.append(self.c6)

        s1 = self.config.get("s1_prefix_reuse", {})
        if s1.get("enabled"):
            self.s1 = PrefixReuseAudit(
                enforce_monotonic=bool(s1.get("enforce_monotonic", False)),
                allow_window_eviction=bool(s1.get("allow_window_eviction", True)),
            )

        s2 = self.config.get("s2_state_switch", {})
        if s2.get("enabled"):
            self.s2 = StateSwitchHook(
                vector_path=self._artifact(s2, "vector_path"),
                scale=float(s2.get("scale", 1.0)),
                steps_after_interrupt=int(s2.get("steps_after_interrupt", 2)),
            )
            self.s2.install(model, layer_path=str(s2.get("layer", "llm.model.layers.-1")))
            self._objects.append(self.s2)

    def on_session_start(self, model: Any) -> None:
        # Some upstream revisions initialize the streaming processor lazily in
        # set_duplex_mode(); re-apply C3 placeholder alignment after that point.
        if self.c3 is not None:
            self.c3.configure_processor(model)

    def before_step(self, frames: list[Image.Image], audio: np.ndarray, interrupt: bool = False) -> None:
        if self.c4 is not None:
            self.c4.before_step(frames, audio)
        if interrupt and self.s2 is not None:
            self.s2.trigger()

    def after_step(self, kv_cache_length: int | None) -> None:
        if self.s1 is not None:
            self.s1.observe_kv(kv_cache_length)

    def events(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for component in [self.adapter, self.c3, self.c4, self.c5, self.c6, self.s1, self.s2]:
            if component is not None:
                rows.append(component.event())
        return rows

    def reset(self) -> None:
        for component in [self.adapter, self.c3, self.c4, self.c5, self.c6, self.s2]:
            if component is not None:
                component.reset()
        if self.s1 is not None:
            self.s1.reset()

    def close(self) -> None:
        for obj in reversed(self._objects):
            close = getattr(obj, "close", None)
            if close:
                close()
        self._objects.clear()
