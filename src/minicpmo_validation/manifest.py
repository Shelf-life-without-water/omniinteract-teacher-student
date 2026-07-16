from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path

from .jsonl import read_jsonl, write_jsonl
from .schemas import ManifestRecord

_DIGIT_RE = re.compile(r"(\d+)")


def natural_key(text: str) -> tuple[object, ...]:
    return tuple(int(part) if part.isdigit() else part.lower() for part in _DIGIT_RE.split(text))


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_manifest(path: Path) -> str:
    return sha256_file(path)


def locate_data_root(root: Path) -> Path:
    candidates = [root, root / "data", root / "OmniInteract" / "data"]
    for candidate in candidates:
        if all((candidate / subset).exists() for subset in ["1q1a", "1q1a_math", "1qna"]):
            return candidate.resolve()
    raise FileNotFoundError(
        f"Cannot find OmniInteract subsets under {root}. Expected 1q1a, 1q1a_math, and 1qna."
    )


def _records_from_mapped_subset(data_root: Path, subset: str, hash_mode: str) -> list[ManifestRecord]:
    subset_root = data_root / subset
    map_path = subset_root / "video_json_map.json"
    if not map_path.is_file():
        raise FileNotFoundError(map_path)
    payload = json.loads(map_path.read_text(encoding="utf-8"))
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise ValueError(f"Missing entries list in {map_path}")
    rows: list[tuple[str, str, str | None]] = []
    for entry in entries:
        video = str(entry["video"])
        annotation = str(entry["annotation"])
        rows.append((video, annotation, entry.get("scene_type")))
    rows.sort(key=lambda x: natural_key(x[0]))
    records = []
    for video_rel_local, ann_rel_local, scene_type in rows:
        video = subset_root / video_rel_local
        ann = subset_root / ann_rel_local
        if not video.is_file() or not ann.is_file():
            raise FileNotFoundError(f"Missing pair: {video} / {ann}")
        stem = Path(video_rel_local).stem
        records.append(
            ManifestRecord(
                ordinal=0,
                sample_id=f"{subset}:{stem}",
                subset=subset,
                video_path=str(video.relative_to(data_root)),
                annotation_path=str(ann.relative_to(data_root)),
                scene_type=scene_type,
                video_sha256=sha256_file(video) if hash_mode == "full" else None,
                annotation_sha256=sha256_file(ann),
                video_bytes=video.stat().st_size,
            )
        )
    return records


def _records_from_1qna(data_root: Path, hash_mode: str) -> list[ManifestRecord]:
    root = data_root / "1qna"
    videos_root = root / "videos_bench"
    annotations_root = root / "annotations"
    videos = sorted(videos_root.rglob("*.mp4"), key=lambda p: natural_key(str(p.relative_to(videos_root))))
    records: list[ManifestRecord] = []
    for video in videos:
        rel = video.relative_to(videos_root)
        ann = annotations_root / rel.with_suffix(".json")
        if not ann.is_file():
            # Some releases flatten or rename annotations. A unique stem fallback is deterministic.
            matches = sorted(annotations_root.rglob(f"{video.stem}.json"))
            if len(matches) != 1:
                raise FileNotFoundError(f"No unique annotation for {video}; candidates={matches}")
            ann = matches[0]
        sub_id = rel.with_suffix("").as_posix()
        records.append(
            ManifestRecord(
                ordinal=0,
                sample_id=f"1qna:{sub_id}",
                subset="1qna",
                video_path=str(video.relative_to(data_root)),
                annotation_path=str(ann.relative_to(data_root)),
                scene_type="1qna",
                video_sha256=sha256_file(video) if hash_mode == "full" else None,
                annotation_sha256=sha256_file(ann),
                video_bytes=video.stat().st_size,
            )
        )
    return records


def build_omniinteract_records(
    dataset_root: str | Path,
    hash_mode: str = "full",
    expected_total: int = 250,
) -> tuple[Path, list[ManifestRecord]]:
    if hash_mode not in {"full", "metadata"}:
        raise ValueError("hash_mode must be 'full' or 'metadata'")
    data_root = locate_data_root(Path(dataset_root))
    records = []
    records.extend(_records_from_mapped_subset(data_root, "1q1a", hash_mode))
    records.extend(_records_from_mapped_subset(data_root, "1q1a_math", hash_mode))
    records.extend(_records_from_1qna(data_root, hash_mode))
    if len(records) != expected_total:
        counts: dict[str, int] = {}
        for row in records:
            counts[row.subset] = counts.get(row.subset, 0) + 1
        raise ValueError(f"Expected {expected_total} records, found {len(records)}: {counts}")
    seen: set[str] = set()
    for ordinal, row in enumerate(records, 1):
        if row.sample_id in seen:
            raise ValueError(f"Duplicate sample_id: {row.sample_id}")
        seen.add(row.sample_id)
        row.ordinal = ordinal
    return data_root, records


def _stable_sample_rank(sample_id: str, seed: int) -> str:
    """Return a cross-platform deterministic rank for stratified sampling."""
    payload = f"{seed}\0{sample_id}".encode()
    return hashlib.sha256(payload).hexdigest()


def select_stratified_records(
    records: list[ManifestRecord],
    quotas: dict[str, int],
    seed: int = 42,
    subset_order: tuple[str, ...] = ("1q1a", "1q1a_math", "1qna"),
) -> list[ManifestRecord]:
    """Select a fixed stratified subset by SHA-256 rank, without replacement.

    Hash ranking avoids dependence on Python/NumPy RNG implementations. The selected
    records are emitted in subset order and natural sample-id order so every method
    consumes the same stable 25-record sequence.
    """
    unknown = set(quotas) - set(subset_order)
    if unknown:
        raise ValueError(f"Unknown quota subsets: {sorted(unknown)}")
    selected: list[ManifestRecord] = []
    for subset in subset_order:
        quota = int(quotas.get(subset, 0))
        if quota < 0:
            raise ValueError(f"Negative quota for {subset}: {quota}")
        pool = [row for row in records if row.subset == subset]
        if quota > len(pool):
            raise ValueError(f"Quota {quota} exceeds {subset} size {len(pool)}")
        ranked = sorted(
            pool,
            key=lambda row: (_stable_sample_rank(row.sample_id, seed), natural_key(row.sample_id)),
        )
        chosen = sorted(ranked[:quota], key=lambda row: natural_key(row.sample_id))
        selected.extend(chosen)
    if len(selected) != sum(int(value) for value in quotas.values()):
        raise AssertionError("Stratified selection count mismatch")
    return selected


def write_locked_manifests(
    dataset_root: str | Path,
    all_path: str | Path,
    selected_path: str | Path,
    quotas: dict[str, int] | None = None,
    selection_seed: int = 42,
    hash_mode: str = "full",
    expected_total: int = 250,
) -> dict[str, object]:
    quotas = quotas or {"1q1a": 15, "1q1a_math": 6, "1qna": 4}
    data_root, records = build_omniinteract_records(dataset_root, hash_mode, expected_total)
    selected = select_stratified_records(records, quotas=quotas, seed=selection_seed)
    all_p, selected_p = Path(all_path), Path(selected_path)
    write_jsonl(all_p, (r.model_dump(mode="json") for r in records))
    selected_rows = []
    for ordinal, row in enumerate(selected, 1):
        payload = row.model_copy(deep=True)
        payload.ordinal = ordinal
        selected_rows.append(payload)
    write_jsonl(selected_p, (r.model_dump(mode="json") for r in selected_rows))
    all_hash = sha256_manifest(all_p)
    selected_hash = sha256_manifest(selected_p)
    all_p.with_suffix(all_p.suffix + ".sha256").write_text(f"{all_hash}  {all_p.name}\n")
    selected_p.with_suffix(selected_p.suffix + ".sha256").write_text(
        f"{selected_hash}  {selected_p.name}\n"
    )
    per_subset = {subset: sum(row.subset == subset for row in selected_rows) for subset in quotas}
    meta = {
        "dataset_root": str(data_root),
        "expected_total": expected_total,
        "actual_total": len(records),
        "selection": {
            "policy": "stratified_sha256_without_replacement",
            "subset_order": ["1q1a", "1q1a_math", "1qna"],
            "selection_seed": selection_seed,
            "quotas": quotas,
            "n": len(selected_rows),
            "per_subset": per_subset,
            "selected_ids": [r.sample_id for r in selected_rows],
        },
        "hash_mode": hash_mode,
        "all_manifest_sha256": all_hash,
        "selected_manifest_sha256": selected_hash,
    }
    meta_path = selected_p.with_suffix(".selection.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def load_manifest(path: str | Path) -> list[ManifestRecord]:
    return [ManifestRecord.model_validate(row) for row in read_jsonl(path)]


def verify_manifest(path: str | Path, dataset_root: str | Path, full_hash: bool = False) -> list[str]:
    root = locate_data_root(Path(dataset_root))
    errors: list[str] = []
    rows = load_manifest(path)
    ids: set[str] = set()
    for row in rows:
        if row.sample_id in ids:
            errors.append(f"duplicate sample_id: {row.sample_id}")
        ids.add(row.sample_id)
        video, ann = row.resolve(root)
        if not video.is_file():
            errors.append(f"missing video: {video}")
        if not ann.is_file():
            errors.append(f"missing annotation: {ann}")
        if ann.is_file() and row.annotation_sha256 and sha256_file(ann) != row.annotation_sha256:
            errors.append(f"annotation hash mismatch: {row.sample_id}")
        if full_hash and video.is_file() and row.video_sha256 and sha256_file(video) != row.video_sha256:
            errors.append(f"video hash mismatch: {row.sample_id}")
    return errors


def manifest_ids(rows: Iterable[ManifestRecord]) -> set[str]:
    return {row.sample_id for row in rows}
