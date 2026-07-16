from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class PrefixReuseAudit:
    """Audit the upstream streaming KV contract without replacing official cache logic."""

    enforce_monotonic: bool = False
    allow_window_eviction: bool = True
    observations: int = 0
    evictions: int = 0
    violations: int = 0
    repeated_prefill_tokens: int = 0
    previous_kv_length: int | None = None

    def observe_kv(self, current_length: int | None) -> None:
        if current_length is None:
            return
        self.observations += 1
        if self.previous_kv_length is not None and current_length < self.previous_kv_length:
            if self.allow_window_eviction:
                self.evictions += 1
            else:
                self.violations += 1
                if self.enforce_monotonic:
                    raise RuntimeError(
                        f"KV cache shrank from {self.previous_kv_length} to {current_length}"
                    )
        self.previous_kv_length = current_length

    def reset(self) -> None:
        self.observations = 0
        self.evictions = 0
        self.violations = 0
        self.repeated_prefill_tokens = 0
        self.previous_kv_length = None

    def event(self) -> dict[str, Any]:
        return {
            "component": "s1_prefix_reuse",
            "observations": self.observations,
            "evictions": self.evictions,
            "violations": self.violations,
            "repeated_prefill_tokens": self.repeated_prefill_tokens,
            "previous_kv_length": self.previous_kv_length,
        }
