#!/usr/bin/env python3
"""Fail when repository files contain machine-specific private path prefixes."""
from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

# Concatenate tokens so the scanner does not flag its own source file.
FORBIDDEN = ["/root/" + "autodl-tmp"]
TEXT_SUFFIXES = {
    "", ".py", ".sh", ".bash", ".yaml", ".yml", ".json", ".jsonl", ".md",
    ".txt", ".toml", ".ini", ".cfg", ".env", ".example", ".cff", ".dockerfile",
}
SKIP_DIRS = {".git", ".pytest_cache", ".ruff_cache", ".mypy_cache", "__pycache__"}


def scan_text(path: Path) -> list[str]:
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    return [needle for needle in FORBIDDEN if needle in content]


def iter_files(root: Path):
    for current, dirs, files in os.walk(root):
        dirs[:] = [name for name in dirs if name not in SKIP_DIRS]
        base = Path(current)
        for name in files:
            yield base / name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    findings: list[str] = []
    for path in iter_files(root):
        rel = path.relative_to(root).as_posix()
        for needle in FORBIDDEN:
            if needle in rel:
                findings.append(f"filename: {rel}")
        if path.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(path) as archive:
                    for name in archive.namelist():
                        for needle in FORBIDDEN:
                            if needle in name:
                                findings.append(f"zip member: {rel}:{name}")
            except zipfile.BadZipFile:
                pass
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {"Dockerfile", "Makefile", "LICENSE", "NOTICE"}:
            hits = scan_text(path)
            findings.extend(f"content: {rel}: {hit}" for hit in hits)
    if findings:
        print("Machine-specific path prefix detected:")
        print("\n".join(f"  - {row}" for row in findings))
        raise SystemExit(1)
    print(f"OK: no forbidden machine-specific prefixes under {root}")


if __name__ == "__main__":
    main()
