#!/usr/bin/env python3
"""Inspect the installed MiniCPM-o 4.5 source/API without loading weights."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from minicpmo_validation.config import load_paths

PATTERNS = {
    "chunk_ms": re.compile(r"\bCHUNK_MS\b\s*=\s*([^\n#]+)"),
    "first_chunk_ms": re.compile(r"\bFIRST_CHUNK_MS\b\s*=\s*([^\n#]+)"),
    "query_num": re.compile(r"\bquery_num\b\s*=\s*([^,\n#]+)"),
    "image_feature_size": re.compile(r"\bimage_feature_size\b\s*=\s*([^,\n#]+)"),
}


def scan_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    values = {name: sorted({m.group(1).strip() for m in pattern.finditer(text)}) for name, pattern in PATTERNS.items()}
    symbols = {
        name: bool(re.search(rf"\b{name}\b", text))
        for name in ["as_duplex", "set_duplex_mode", "streaming_prefill", "streaming_generate", "get_vision_embedding", "get_cache_length"]
    }
    return {"path": str(path), "values": values, "symbols": symbols}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = load_paths(args.paths)
    model_root = paths.resolve_model()
    candidates = [
        model_root / "modeling_minicpmo.py",
        model_root / "processing_minicpmo.py",
        paths.repos["minicpmo_demo"] / "MiniCPMO45" / "modeling_minicpmo_unified.py",
        paths.repos["minicpmo_demo"] / "core" / "processors" / "unified.py",
    ]
    rows = [scan_file(path) for path in candidates if path.is_file()]
    payload = {
        "model_root": str(model_root),
        "demo_repo": str(paths.repos["minicpmo_demo"]),
        "files": rows,
        "required_public_api": ["set_duplex_mode", "prepare", "prefill", "generate", "finalize"],
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
