from __future__ import annotations

from pathlib import Path

from ..manifest import load_manifest, manifest_ids


def _nonempty_hashes(rows: list[object], field: str) -> set[str]:
    values: set[str] = set()
    for row in rows:
        value = getattr(row, field, None)
        if value:
            values.add(str(value))
    return values


def assert_disjoint_manifests(
    train_manifest: str | Path,
    eval_manifest: str | Path,
    unsafe_allow_overlap: bool = False,
) -> dict[str, object]:
    """Reject overlap against the complete held-out benchmark."""
    train_rows = load_manifest(train_manifest)
    eval_rows = load_manifest(eval_manifest)
    train_ids = manifest_ids(train_rows)
    eval_ids = manifest_ids(eval_rows)
    id_overlap = sorted(train_ids & eval_ids)
    video_overlap = sorted(
        _nonempty_hashes(train_rows, "video_sha256")
        & _nonempty_hashes(eval_rows, "video_sha256")
    )
    annotation_overlap = sorted(
        _nonempty_hashes(train_rows, "annotation_sha256")
        & _nonempty_hashes(eval_rows, "annotation_sha256")
    )
    report = {
        "train_count": len(train_ids),
        "heldout_count": len(eval_ids),
        "id_overlap_count": len(id_overlap),
        "video_hash_overlap_count": len(video_overlap),
        "annotation_hash_overlap_count": len(annotation_overlap),
        "overlap_ids": id_overlap,
        "overlap_video_sha256": video_overlap,
        "overlap_annotation_sha256": annotation_overlap,
    }
    if (id_overlap or video_overlap or annotation_overlap) and not unsafe_allow_overlap:
        raise ValueError(
            "Training data overlap with the held-out OmniInteract-250 benchmark was detected. "
            "No OmniInteract sample may be used for training, validation, calibration, early "
            "stopping, or checkpoint selection. "
            f"ids={id_overlap[:10]}, video_hashes={video_overlap[:3]}, "
            f"annotation_hashes={annotation_overlap[:3]}"
        )
    return report
