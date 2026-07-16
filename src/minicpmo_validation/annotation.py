from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson

_TIME_KEYS = {
    "interrupt_time",
    "interruption_time",
    "interrupt_onset",
    "interruption_onset",
    "user_interrupt_time",
    "user_speech_start",
    "interrupt_start",
}


def load_annotation(path: Path) -> Any:
    return orjson.loads(path.read_bytes())


def _numeric(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def extract_interrupt_onsets(annotation: Any) -> list[float]:
    values: set[float] = set()

    def walk(node: Any, parent_key: str = "") -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                k = str(key).lower()
                if k in _TIME_KEYS:
                    number = _numeric(value)
                    if number is not None and number >= 0:
                        values.add(number)
                elif "interrupt" in k and isinstance(value, list | tuple):
                    for item in value:
                        number = _numeric(item)
                        if number is not None and number >= 0:
                            values.add(number)
                walk(value, k)
        elif isinstance(node, list):
            for item in node:
                walk(item, parent_key)

    walk(annotation)
    return sorted(values)


def interval_contains(onsets: list[float], start_s: float, end_s: float, tolerance: float = 1e-6) -> bool:
    return any(start_s - tolerance <= value < end_s + tolerance for value in onsets)


def extract_continuation_masks(annotation: Any) -> list[dict[str, Any]]:
    """Extract explicit four-slot unfinished masks near interruption annotations.

    Accepted fields are intentionally narrow: ``unfinished_mask`` or
    ``continuation_mask`` must be a length-4 numeric/bool list. A sibling
    interruption-time field supplies the timestamp. No all-ones fallback is created;
    C6 training fails closed when supervision is absent.
    """
    rows: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            mask = node.get("unfinished_mask", node.get("continuation_mask"))
            if isinstance(mask, list) and len(mask) == 4 and all(isinstance(x, bool | int | float) for x in mask):
                onset = None
                for key in _TIME_KEYS:
                    if key in node:
                        onset = _numeric(node[key])
                        if onset is not None:
                            break
                if onset is not None and onset >= 0:
                    rows.append(
                        {
                            "interrupt_s": float(onset),
                            "unfinished_mask": [float(bool(x)) for x in mask],
                            "source": "annotation",
                        }
                    )
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(annotation)
    dedup: dict[tuple[float, tuple[float, ...]], dict[str, Any]] = {}
    for row in rows:
        key = (round(float(row["interrupt_s"]), 6), tuple(row["unfinished_mask"]))
        dedup[key] = row
    return sorted(dedup.values(), key=lambda row: float(row["interrupt_s"]))
