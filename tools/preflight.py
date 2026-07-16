#!/usr/bin/env python3
"""Read-only preflight for models, repositories, data, manifests and runtime."""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from minicpmo_validation.config import load_paths
from minicpmo_validation.manifest import build_omniinteract_records, verify_manifest


def command_version(name: str) -> dict[str, Any]:
    path = shutil.which(name)
    result: dict[str, Any] = {"path": path, "ok": bool(path)}
    if path:
        try:
            proc = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=10)
            first = (proc.stdout or proc.stderr).splitlines()
            result["version"] = first[0][:300] if first else ""
        except Exception as exc:  # pragma: no cover - platform dependent
            result["version_error"] = repr(exc)
    return result


def inspect_model(paths: Any) -> dict[str, Any]:
    try:
        root = paths.resolve_model()
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    config_path = root / "config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    required = ["modeling_minicpmo.py", "configuration_minicpmo.py", "processing_minicpmo.py"]
    return {
        "ok": all((root / name).is_file() for name in required),
        "root": str(root),
        "architecture": payload.get("architectures"),
        "model_type": payload.get("model_type"),
        "torch_dtype": payload.get("torch_dtype"),
        "required_remote_code": {name: (root / name).is_file() for name in required},
        "weight_index": (root / "model.safetensors.index.json").is_file(),
        "weight_shards": len(list(root.glob("model-*-of-*.safetensors"))),
    }


def inspect_torch() -> dict[str, Any]:
    result: dict[str, Any] = {"installed": importlib.util.find_spec("torch") is not None}
    if not result["installed"]:
        return result
    import torch

    result.update(
        {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
            "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--strict-downloads", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = load_paths(args.paths)
    checks: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "commands": {name: command_version(name) for name in ["git", "git-lfs", "ffmpeg", "ffprobe", "hf", "gdown"]},
        "torch": inspect_torch(),
        "model": inspect_model(paths),
        "repositories": {name: {"path": str(path), "exists": path.is_dir()} for name, path in paths.repos.items()},
        "datasets": {name: {"path": str(path), "exists": path.exists()} for name, path in paths.datasets.items()},
        "manifests": {name: {"path": str(path), "exists": path.is_file()} for name, path in paths.manifests.items()},
    }
    try:
        data_root, records = build_omniinteract_records(paths.datasets["omniinteract"], hash_mode="metadata")
        counts: dict[str, int] = {}
        for row in records:
            counts[row.subset] = counts.get(row.subset, 0) + 1
        checks["omniinteract"] = {"ok": True, "data_root": str(data_root), "total": len(records), "counts": counts}
    except Exception as exc:
        checks["omniinteract"] = {"ok": False, "error": str(exc)}
    primary = paths.manifests.get("omniinteract_stratified25")
    if primary and primary.is_file():
        errors = verify_manifest(primary, paths.datasets["omniinteract"], full_hash=False)
        checks["primary_manifest"] = {"ok": not errors, "errors": errors}
    else:
        checks["primary_manifest"] = {"ok": False, "error": "not generated"}

    required_commands = ["git", "ffmpeg", "ffprobe"]
    failures = [f"command:{name}" for name in required_commands if not checks["commands"][name]["ok"]]
    if not checks["model"]["ok"]:
        failures.append("model:minicpmo")
    if not checks["omniinteract"]["ok"]:
        failures.append("dataset:omniinteract")
    if not checks["primary_manifest"]["ok"]:
        failures.append("manifest:stratified25")
    if args.strict_downloads:
        optional_repositories = {"minicpmo_family", "vllm_omni_pr3907"}
        optional_datasets = {"instructs2s_200k", "videofdb"}
        failures.extend(
            f"repo:{name}"
            for name, row in checks["repositories"].items()
            if not row["exists"] and name not in optional_repositories
        )
        failures.extend(
            f"dataset:{name}"
            for name, row in checks["datasets"].items()
            if not row["exists"] and name not in optional_datasets
        )
        checks["optional_downloads"] = {
            "repositories": sorted(optional_repositories),
            "datasets": sorted(optional_datasets),
        }
    checks["failures"] = sorted(set(failures))
    checks["ok"] = not failures
    text = json.dumps(checks, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
