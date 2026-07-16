from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for row in read_jsonl(args.candidate_manifest):
        ann_path = Path(str(row["annotation_path"]))
        if not ann_path.is_absolute():
            ann_path = args.pool_root / ann_path
        annotation = json.loads(ann_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "sample_id": row["sample_id"],
                "source_dataset": row["source_dataset"],
                "annotation_path": row["annotation_path"],
                "instruction": (
                    "Identify an interruption or inserted inner task and the unfinished outer-task state. "
                    "Return strict JSON with: sample_id, interrupt_s, goal, remaining, return_point, "
                    "constraint, unfinished_mask. unfinished_mask must contain exactly four binary values "
                    "for [goal, remaining, return_point, constraint]. If no valid interruption-and-return "
                    "structure exists, return usable=false and explain briefly. Do not invent timestamps."
                ),
                "input_annotation": annotation,
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
