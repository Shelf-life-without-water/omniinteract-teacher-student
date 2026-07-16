from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def resolve_attr(root: Any, path: str) -> Any:
    current = root
    for part in path.split("."):
        if not part:
            continue
        if isinstance(current, list | tuple) or current.__class__.__name__ == "ModuleList" or part.lstrip("-").isdigit() and hasattr(current, "__getitem__"):
            current = current[int(part)]
        else:
            current = getattr(current, part)
    return current


def candidate_named_modules(model: Any, suffixes: Iterable[str]) -> list[tuple[str, Any]]:
    suffixes = tuple(suffixes)
    rows = []
    for name, module in model.named_modules():
        if any(name == suffix or name.endswith(f".{suffix}") for suffix in suffixes):
            rows.append((name, module))
    return rows


def resolve_module(model: Any, preferred: list[str], suffixes: list[str] | None = None) -> tuple[str, Any]:
    errors: list[str] = []
    for path in preferred:
        try:
            return path, resolve_attr(model, path)
        except Exception as exc:
            errors.append(f"{path}: {exc!r}")
    if suffixes:
        candidates = candidate_named_modules(model, suffixes)
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            errors.append(f"ambiguous suffix candidates: {[name for name, _ in candidates]}")
    raise AttributeError("Cannot resolve module. " + "; ".join(errors))
