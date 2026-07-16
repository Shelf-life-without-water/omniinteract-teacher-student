from __future__ import annotations

import importlib.util
from pathlib import Path


def test_repository_contains_no_private_prefix() -> None:
    repo = Path(__file__).resolve().parents[1]
    tool_path = repo / "tools/check_no_private_paths.py"
    spec = importlib.util.spec_from_file_location("path_scan", tool_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    findings = []
    for path in module.iter_files(repo):
        rel = path.relative_to(repo).as_posix()
        for needle in module.FORBIDDEN:
            if needle in rel:
                findings.append(rel)
        if path.suffix.lower() in module.TEXT_SUFFIXES or path.name in {
            "Dockerfile",
            "Makefile",
            "LICENSE",
            "NOTICE",
        }:
            findings.extend(module.scan_text(path))
    assert findings == []
