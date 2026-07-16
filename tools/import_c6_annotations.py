from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def validate(item: dict[str, Any]) -> dict[str, Any] | None:
    if item.get("usable") is False:
        return None
    mask = item.get("unfinished_mask")
    if not isinstance(mask, list) or len(mask) != 4 or any(value not in (0, 1, False, True) for value in mask):
        raise ValueError(f"Invalid unfinished_mask for {item.get('sample_id')}: {mask}")
    required = ["sample_id", "interrupt_s", "goal", "remaining", "return_point", "constraint"]
    missing = [key for key in required if key not in item]
    if missing:
        raise ValueError(f"Missing C6 fields for {item.get('sample_id')}: {missing}")
    return {
        "interrupt_s": float(item["interrupt_s"]),
        "goal": str(item["goal"]),
        "remaining": str(item["remaining"]),
        "return_point": str(item["return_point"]),
        "constraint": str(item["constraint"]),
        "unfinished_mask": [int(bool(value)) for value in mask],
        "annotation_source": str(item.get("annotation_source", "external_teacher")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()

    candidates = {str(row["sample_id"]): row for row in read_jsonl(args.candidate_manifest)}
    responses = read_jsonl(args.annotations)
    seen: set[str] = set()
    accepted: list[dict[str, Any]] = []
    for response in responses:
        sample_id = str(response.get("sample_id", ""))
        if not sample_id or sample_id not in candidates:
            raise ValueError(f"Unknown C6 sample_id: {sample_id!r}")
        if sample_id in seen:
            raise ValueError(f"Duplicate C6 annotation: {sample_id}")
        seen.add(sample_id)
        parsed = validate(response)
        if parsed is None:
            continue
        row = dict(candidates[sample_id])
        ann_path = Path(str(row["annotation_path"]))
        if not ann_path.is_absolute():
            ann_path = args.pool_root / ann_path
        payload = json.loads(ann_path.read_text(encoding="utf-8"))
        payload.setdefault("continuation_annotations", []).append(parsed)
        ann_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        row["annotation_sha256"] = sha256_file(ann_path)
        accepted.append(row)

    accepted.sort(key=lambda row: str(row["sample_id"]))
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.output_manifest.open("w", encoding="utf-8") as handle:
        for row in accepted:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"accepted": len(accepted), "responses": len(responses), "output": str(args.output_manifest)}, indent=2))


if __name__ == "__main__":
    main()
