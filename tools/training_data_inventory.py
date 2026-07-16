from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac"}
VIDEO_SUFFIXES = {".mp4", ".mkv", ".webm", ".mov", ".avi"}


def count_files(root: Path, suffixes: set[str]) -> int:
    if not root.exists():
        return 0
    return sum(1 for p in root.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)


def count_pattern(root: Path, pattern: str) -> int:
    if not root.exists():
        return 0
    return sum(1 for p in root.rglob(pattern) if p.is_file())


def inspect(workspace: Path) -> dict[str, Any]:
    datasets = workspace / "datasets"
    specs = {
        "instructs2s_200k": {
            "root": datasets / "InstructS2S-200K",
            "alternates": [datasets / "ICTNLP" / "InstructS2S-200K"],
            "markers": [".extracted.ok"],
            "required_any": ["*.json", "*.jsonl"],
            "role": "B1/C1/C5 auxiliary speech interaction",
        },
        "relays2s": {
            "root": datasets / "RelayS2S",
            "markers": [".extracted.ok"],
            "required_any": ["train.jsonl"],
            "role": "B1/C1/C6/C7 duplex speech interaction",
        },
        "omnivideo_100k": {
            "root": datasets / "OmniVideo-100K",
            "markers": [".videos_extracted.ok"],
            "required_any": ["train_oe_70k.jsonl", "train_mcq_30k.jsonl"],
            "role": "C2/C5 audio-visual reasoning",
        },
        "futureomni_off": {
            "root": datasets / "FutureOmni-OFF",
            "markers": [],
            "required_any": ["futureomni-7k.json"],
            "role": "C2/C5 causal audio-visual forecasting",
        },
        "humdial_fdbench": {
            "root": datasets / "HumDial-FDBench",
            "alternates": [datasets / "ASLP-lab" / "HumDial-FDBench"],
            "markers": [],
            "required_any": ["*.json", "*.jsonl"],
            "role": "C1/C6/S2 real duplex interaction when train/dev splits are present",
        },
        "instructs2s_eval": {
            "root": datasets / "InstructS2S-Eval",
            "alternates": [datasets / "ICTNLP" / "InstructS2S-Eval"],
            "markers": [],
            "required_any": ["*.json", "*.jsonl", "*.wav"],
            "role": "evaluation only; not a training source",
        },
    }
    result: dict[str, Any] = {"workspace": str(workspace), "datasets": {}}
    for name, spec in specs.items():
        root = Path(spec["root"])
        if not root.exists():
            for alternate in spec.get("alternates", []):
                alternate = Path(alternate)
                if alternate.exists():
                    root = alternate
                    break
        required_hits = {pattern: count_pattern(root, pattern) for pattern in spec["required_any"]}
        marker_hits = {marker: (root / marker).exists() for marker in spec["markers"]}
        exists = root.exists()
        has_required = any(value > 0 for value in required_hits.values()) if required_hits else exists
        complete = bool(exists and has_required and all(marker_hits.values()))
        if name == "futureomni_off":
            complete = bool(exists and has_required and count_files(root / "data" / "videos", VIDEO_SUFFIXES) > 0)
        result["datasets"][name] = {
            "root": str(root),
            "exists": exists,
            "complete": complete,
            "role": spec["role"],
            "markers": marker_hits,
            "required_hits": required_hits,
            "audio_files": count_files(root, AUDIO_SUFFIXES),
            "video_files": count_files(root, VIDEO_SUFFIXES),
            "json_files": count_pattern(root, "*.json") + count_pattern(root, "*.jsonl"),
        }
    result["ready_for"] = {
        "b1_c1": all(result["datasets"][key]["complete"] for key in ["instructs2s_200k", "relays2s"]),
        "c2": all(result["datasets"][key]["complete"] for key in ["omnivideo_100k", "futureomni_off"]),
        "c5": all(result["datasets"][key]["complete"] for key in ["omnivideo_100k", "futureomni_off"]),
        "c6": result["datasets"]["relays2s"]["complete"],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    report = inspect(args.workspace.expanduser().resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.strict and not all(report["ready_for"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
