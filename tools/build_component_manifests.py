from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_no} is not a JSON object")
                rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def rank(seed: int, family: str, split: str, sample_id: str) -> str:
    return hashlib.sha256(f"{seed}\0{family}\0{split}\0{sample_id}".encode()).hexdigest()


def contains_continuation_mask(value: Any) -> bool:
    if isinstance(value, dict):
        for key in ("unfinished_mask", "continuation_mask"):
            mask = value.get(key)
            if isinstance(mask, list) and len(mask) == 4:
                return True
        return any(contains_continuation_mask(item) for item in value.values())
    if isinstance(value, list):
        return any(contains_continuation_mask(item) for item in value)
    return False


def annotation_has_mask(row: dict[str, Any], pool_root: Path) -> bool:
    raw = row.get("annotation_path")
    if not raw:
        return False
    path = Path(str(raw))
    if not path.is_absolute():
        path = pool_root / path
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return contains_continuation_mask(payload)


def source_name(row: dict[str, Any]) -> str:
    value = str(row.get("source_dataset", "")).strip()
    if not value:
        raise ValueError(f"Missing source_dataset for {row.get('sample_id')}")
    return value


def assert_external(rows: list[dict[str, Any]]) -> None:
    forbidden = [
        row.get("sample_id")
        for row in rows
        if "omniinteract" in str(row.get("sample_id", "")).lower()
        or "omniinteract" in source_name(row).lower()
    ]
    if forbidden:
        raise ValueError(f"OmniInteract is forbidden in training manifests: {forbidden[:5]}")


def deduplicate(rows: list[dict[str, Any]], family: str) -> list[dict[str, Any]]:
    dedup: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row["sample_id"])
        if sample_id in dedup:
            raise ValueError(f"Duplicate sample_id in {family}: {sample_id}")
        dedup[sample_id] = row
    return list(dedup.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--families", default="b1,c1,c2,c5,c6")
    parser.add_argument("--allow-small-c6", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg.get("selection_seed", 42))
    selected_families = [item.strip() for item in args.families.split(",") if item.strip()]
    output_index: dict[str, Any] = {"version": cfg.get("version", 2), "seed": seed, "families": {}}

    for family in selected_families:
        family_cfg = cfg["families"][family]
        requested: dict[str, int] = {str(k): int(v) for k, v in family_cfg["source_caps"].items()}
        candidates: list[dict[str, Any]] = []
        available: dict[str, int] = {}

        for source, cap in requested.items():
            path = args.source_dir / f"{source}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(f"Missing source manifest for {family}: {path}")
            rows = read_jsonl(path)
            assert_external(rows)
            available[source] = len(rows)
            rows.sort(key=lambda row: rank(seed, family, f"source:{source}", str(row["sample_id"])))
            candidates.extend(rows[:cap])

        candidates = deduplicate(candidates, family)
        candidate_path = args.output_dir / family / f"{family}_candidates.jsonl"
        write_jsonl(candidate_path, candidates)

        selected = candidates
        if bool(family_cfg.get("requires_continuation_mask", False)):
            selected = [row for row in candidates if annotation_has_mask(row, args.pool_root)]
            minimum = int(family_cfg.get("minimum_annotated_samples", 1))
            if len(selected) < minimum and not args.allow_small_c6:
                raise RuntimeError(
                    f"{family} has only {len(selected)} continuation-annotated samples; "
                    f"minimum={minimum}. Annotate {candidate_path} and rerun."
                )

        selected = sorted(selected, key=lambda row: rank(seed, family, "all", str(row["sample_id"])))
        dev_count = int(family_cfg["dev_count"])
        pilot_count = int(family_cfg["pilot_train_count"])
        if len(selected) <= dev_count + pilot_count:
            raise RuntimeError(
                f"{family} has {len(selected)} rows, not enough for dev={dev_count} and pilot={pilot_count}"
            )

        # Freeze dev first. The full train set is everything else. The pilot set is a
        # deterministic subset of the full train set, so pilot/full comparisons cannot
        # be confounded by different data domains.
        dev = sorted(selected, key=lambda row: rank(seed, family, "dev", str(row["sample_id"])))[:dev_count]
        dev_ids = {str(row["sample_id"]) for row in dev}
        full_train = [row for row in selected if str(row["sample_id"]) not in dev_ids]
        full_train.sort(key=lambda row: rank(seed, family, "full", str(row["sample_id"])))
        pilot_train = sorted(
            full_train, key=lambda row: rank(seed, family, "pilot", str(row["sample_id"]))
        )[:pilot_count]

        family_dir = args.output_dir / family
        paths = {
            "pilot_train": family_dir / f"{family}_pilot_train.jsonl",
            "full_train": family_dir / f"{family}_full_train.jsonl",
            "dev": family_dir / f"{family}_dev.jsonl",
            "all": family_dir / f"{family}_all.jsonl",
        }
        write_jsonl(paths["pilot_train"], pilot_train)
        write_jsonl(paths["full_train"], full_train)
        write_jsonl(paths["dev"], dev)
        write_jsonl(paths["all"], selected)

        pilot_ids = {str(row["sample_id"]) for row in pilot_train}
        full_ids = {str(row["sample_id"]) for row in full_train}
        if not pilot_ids <= full_ids:
            raise AssertionError(f"Pilot is not a subset of full train for {family}")
        if full_ids & dev_ids:
            raise AssertionError(f"Full train/dev overlap in {family}")

        lock = {
            "family": family,
            "description": family_cfg.get("description", ""),
            "variants": list(family_cfg["variants"]),
            "selection_seed": seed,
            "selection_metric": family_cfg.get("selection_metric", "validation.total"),
            "selection_mode": family_cfg.get("selection_mode", "min"),
            "requested_source_caps": requested,
            "available_source_rows": available,
            "candidate_rows": len(candidates),
            "selected_rows": len(selected),
            "pilot_train_rows": len(pilot_train),
            "full_train_rows": len(full_train),
            "dev_rows": len(dev),
            "selected_source_counts": dict(Counter(source_name(row) for row in selected)),
            "pilot_source_counts": dict(Counter(source_name(row) for row in pilot_train)),
            "full_source_counts": dict(Counter(source_name(row) for row in full_train)),
            "dev_source_counts": dict(Counter(source_name(row) for row in dev)),
            "pilot_train_sha256": sha256_file(paths["pilot_train"]),
            "full_train_sha256": sha256_file(paths["full_train"]),
            "dev_sha256": sha256_file(paths["dev"]),
            "all_sha256": sha256_file(paths["all"]),
            "candidate_sha256": sha256_file(candidate_path),
            "pilot_train_path": str(paths["pilot_train"].resolve()),
            "full_train_path": str(paths["full_train"].resolve()),
            "dev_path": str(paths["dev"].resolve()),
            "all_path": str(paths["all"].resolve()),
            "candidate_path": str(candidate_path.resolve()),
        }
        lock_path = family_dir / f"{family}_lock.json"
        lock_path.write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
        output_index["families"][family] = lock
        print(json.dumps(lock, ensure_ascii=False, indent=2))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.output_dir / "component_manifest_index.json"
    index_path.write_text(json.dumps(output_index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(index_path)


if __name__ == "__main__":
    main()
