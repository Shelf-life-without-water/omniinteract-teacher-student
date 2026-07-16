from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def locate_weight(model_path: str | Path, suffixes: tuple[str, ...]) -> tuple[Path, str]:
    root = Path(model_path)
    index_paths = sorted(root.glob("*.safetensors.index.json"))
    if not index_paths:
        index_paths = sorted(root.glob("**/*.safetensors.index.json"))
    for index_path in index_paths:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map", {})
        keys = [key for key in weight_map if key.endswith(suffixes)]
        if keys:
            # Prefer the shortest exact lm_head path over auxiliary heads.
            key = sorted(keys, key=lambda x: (0 if x.endswith("lm_head.weight") else 1, len(x)))[0]
            return index_path.parent / weight_map[key], key
    for shard in sorted(root.glob("*.safetensors")):
        from safetensors import safe_open

        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            keys = [key for key in handle if key.endswith(suffixes)]
            if keys:
                return shard, sorted(keys, key=len)[0]
    raise KeyError(f"No weight ending in {suffixes} found under {root}")


def load_lm_head_weight(model_path: str | Path) -> tuple[Any, dict[str, str]]:
    from safetensors import safe_open

    try:
        shard, key = locate_weight(model_path, ("lm_head.weight",))
    except KeyError:
        shard, key = locate_weight(model_path, ("embed_tokens.weight", "tok_embeddings.weight"))
    with safe_open(str(shard), framework="pt", device="cpu") as handle:
        weight = handle.get_tensor(key).float().contiguous()
    return weight, {"shard": str(shard), "key": key, "shape": str(tuple(weight.shape))}
