#!/usr/bin/env python3
"""Collect local evaluation summaries into a portable CSV/Markdown table."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(f"{prefix}.{key}" if prefix else str(key), item, out)
    elif isinstance(value, list | tuple):
        out[prefix] = json.dumps(value, ensure_ascii=False)
    else:
        out[prefix] = value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    rows: list[dict[str, Any]] = []
    for path in sorted(args.root.rglob("local_eval.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        row: dict[str, Any] = {"experiment": path.parent.name, "source": str(path)}
        flatten("", payload.get("aggregate", payload), row)
        rows.append(row)
    if not rows:
        raise SystemExit(f"No local_eval.json found under {args.root}")
    fields = sorted({key for row in rows for key in row})
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if args.markdown:
        preferred = [x for x in ["experiment", "n", "first_speak_s.mean", "realtime_factor.mean", "step_wall_ms.p95"] if x in fields]
        preferred += [x for x in fields if x not in preferred and not x.startswith("source")][:8]
        lines = ["| " + " | ".join(preferred) + " |", "|" + "|".join(["---"] * len(preferred)) + "|"]
        for row in rows:
            lines.append("| " + " | ".join(str(row.get(key, "")) for key in preferred) + " |")
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.csv)


if __name__ == "__main__":
    main()
