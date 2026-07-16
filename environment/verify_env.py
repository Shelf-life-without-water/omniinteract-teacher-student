from __future__ import annotations

import argparse
import importlib
import json
import platform
import shutil
import sys


def version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
    except Exception:
        return None
    return getattr(mod, "__version__", "unknown")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True)
    args = p.parse_args()
    names = ["torch", "transformers", "accelerate", "numpy", "soundfile", "cv2", "yaml"]
    result = {
        "environment": args.env,
        "python": sys.version,
        "platform": platform.platform(),
        "executables": {x: shutil.which(x) for x in ["ffmpeg", "ffprobe", "git", "git-lfs"]},
        "packages": {x: version(x) for x in names},
    }
    if result["packages"]["torch"]:
        import torch

        result["cuda_available"] = torch.cuda.is_available()
        result["cuda_version"] = torch.version.cuda
        result["cuda_devices"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
    print(json.dumps(result, ensure_ascii=False, indent=2))
    required = ["ffmpeg", "ffprobe", "git"]
    missing = [x for x in required if not result["executables"][x]]
    if missing:
        raise SystemExit(f"Missing executables: {missing}")


if __name__ == "__main__":
    main()
