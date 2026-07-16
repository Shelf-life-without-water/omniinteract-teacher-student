from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from minicpmo_validation.manifest import load_manifest, verify_manifest, write_locked_manifests


def _mapped_subset(root: Path, name: str, count: int) -> None:
    subset = root / name
    videos = subset / "videos"
    annotations = subset / "annotations"
    videos.mkdir(parents=True)
    annotations.mkdir(parents=True)
    entries = []
    for index in range(1, count + 1):
        video = videos / f"sample_{index:04d}.mp4"
        ann = annotations / f"sample_{index:04d}.json"
        video.write_bytes(b"")
        ann.write_text(json.dumps({"id": index}), encoding="utf-8")
        entries.append(
            {
                "video": str(video.relative_to(subset)),
                "annotation": str(ann.relative_to(subset)),
                "scene_type": "synthetic",
            }
        )
    # Reverse the source mapping to prove sampling is independent of source-list order.
    (subset / "video_json_map.json").write_text(
        json.dumps({"entries": list(reversed(entries))}), encoding="utf-8"
    )


def _one_to_many(root: Path, count: int) -> None:
    for index in range(1, count + 1):
        category = "nested_interruption" if index % 2 else "multi_turn"
        video = root / "1qna" / "videos_bench" / category / f"sample_{index:04d}.mp4"
        ann = root / "1qna" / "annotations" / category / f"sample_{index:04d}.json"
        video.parent.mkdir(parents=True, exist_ok=True)
        ann.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"")
        ann.write_text(json.dumps({"id": index}), encoding="utf-8")


def test_stratified25_is_locked_and_reproducible(tmp_path: Path) -> None:
    data = tmp_path / "OmniInteract" / "data"
    _mapped_subset(data, "1q1a", 150)
    _mapped_subset(data, "1q1a_math", 60)
    _one_to_many(data, 40)

    all_path = tmp_path / "all250.jsonl"
    selected_path = tmp_path / "stratified25.jsonl"
    quotas = {"1q1a": 15, "1q1a_math": 6, "1qna": 4}
    meta = write_locked_manifests(
        tmp_path / "OmniInteract",
        all_path,
        selected_path,
        quotas=quotas,
        selection_seed=42,
        hash_mode="metadata",
        expected_total=250,
    )

    all_rows = load_manifest(all_path)
    selected_rows = load_manifest(selected_path)
    assert len(all_rows) == 250
    assert len(selected_rows) == 25
    assert Counter(row.subset for row in selected_rows) == Counter(quotas)
    assert [row.ordinal for row in selected_rows] == list(range(1, 26))
    assert meta["selection"]["policy"] == "stratified_sha256_without_replacement"
    assert meta["selection"]["selection_seed"] == 42
    assert meta["selection"]["quotas"] == quotas
    assert meta["selection"]["n"] == 25
    assert verify_manifest(selected_path, tmp_path / "OmniInteract") == []

    repeated_path = tmp_path / "stratified25_repeat.jsonl"
    repeated_meta = write_locked_manifests(
        tmp_path / "OmniInteract",
        tmp_path / "all250_repeat.jsonl",
        repeated_path,
        quotas=quotas,
        selection_seed=42,
        hash_mode="metadata",
        expected_total=250,
    )
    assert repeated_path.read_bytes() == selected_path.read_bytes()
    assert repeated_meta["selected_manifest_sha256"] == meta["selected_manifest_sha256"]

    changed_seed_path = tmp_path / "stratified25_seed43.jsonl"
    write_locked_manifests(
        tmp_path / "OmniInteract",
        tmp_path / "all250_seed43.jsonl",
        changed_seed_path,
        quotas=quotas,
        selection_seed=43,
        hash_mode="metadata",
        expected_total=250,
    )
    assert changed_seed_path.read_bytes() != selected_path.read_bytes()
