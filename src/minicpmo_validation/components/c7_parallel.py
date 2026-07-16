from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HandoffMessage:
    prefix_end_s: float
    source: str
    text_correction: str | None = None
    plan_tokens_path: str | None = None
    confidence: float | None = None


def select_nonblocking_handoff(messages: list[HandoffMessage], current_prefix_s: float) -> HandoffMessage | None:
    eligible = [m for m in messages if m.prefix_end_s <= current_prefix_s]
    return max(eligible, key=lambda x: x.prefix_end_s) if eligible else None


def correction_frequency(events: list[dict[str, Any]]) -> float:
    if not events:
        return 0.0
    corrections = sum(bool(event.get("text_correction")) for event in events)
    return corrections / len(events)
