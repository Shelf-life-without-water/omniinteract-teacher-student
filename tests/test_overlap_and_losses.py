from __future__ import annotations

import json
from pathlib import Path

import pytest

from minicpmo_validation.distill.overlap import assert_disjoint_manifests


def _manifest(path: Path, ids: list[str]) -> None:
    rows = []
    for i, sample_id in enumerate(ids, 1):
        subset, stem = sample_id.split(":", 1)
        rows.append(
            {
                "ordinal": i,
                "sample_id": sample_id,
                "subset": subset,
                "video_path": f"{stem}.mp4",
                "annotation_path": f"{stem}.json",
            }
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_train_eval_overlap_is_rejected(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    evaluate = tmp_path / "eval.jsonl"
    _manifest(train, ["1q1a:a", "1q1a:b"])
    _manifest(evaluate, ["1q1a:b", "1q1a:c"])
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint_manifests(train, evaluate)


def test_sparse_kl_is_zero_for_equal_support() -> None:
    torch = pytest.importorskip("torch")
    from minicpmo_validation.distill.losses import sparse_conditional_kl

    indices = torch.tensor([1, 3, 8])
    values = torch.tensor([2.0, 1.0, -1.0])
    loss = sparse_conditional_kl(indices, values, indices, values)
    assert float(loss) == pytest.approx(0.0, abs=1e-7)


def test_train_eval_hash_overlap_is_rejected(tmp_path: Path) -> None:
    train = tmp_path / "train_hash.jsonl"
    evaluate = tmp_path / "eval_hash.jsonl"
    train.write_text(
        json.dumps({
            "ordinal": 1,
            "sample_id": "1q1a:external_name",
            "subset": "1q1a",
            "video_path": "external.mp4",
            "annotation_path": "external.json",
            "video_sha256": "same-video-hash",
            "annotation_sha256": "train-ann",
        }) + "\n",
        encoding="utf-8",
    )
    evaluate.write_text(
        json.dumps({
            "ordinal": 1,
            "sample_id": "1q1a:heldout_name",
            "subset": "1q1a",
            "video_path": "heldout.mp4",
            "annotation_path": "heldout.json",
            "video_sha256": "same-video-hash",
            "annotation_sha256": "eval-ann",
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="held-out OmniInteract-250"):
        assert_disjoint_manifests(train, evaluate)
