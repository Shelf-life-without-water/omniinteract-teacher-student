from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from minicpmo_validation.annotation import extract_continuation_masks, extract_interrupt_onsets
from minicpmo_validation.components.c4_feature_reuse import FeatureReuseController


def test_feature_reuse_is_deterministic_and_guarded() -> None:
    frame = Image.new("RGB", (32, 32), color=(10, 20, 30))
    audio = np.zeros(16000, dtype=np.float32)
    controller = FeatureReuseController("visual", 0.99, max_consecutive_reuse=1)
    first = controller.before_step([frame], audio)
    assert first.reuse is False
    controller.cached_output = object()
    second = controller.before_step([frame], audio)
    assert second.reuse is True
    third = controller.before_step([frame], audio)
    assert third.reuse is False
    assert third.reason == "max_consecutive_guard"
    controller.reset()
    assert controller.calls == 0 and controller.reuses == 0
    assert controller.before_step([], audio).reason == "no_visual_input"


def test_fixed_k_merge_preserves_shape_and_mean() -> None:
    torch = pytest.importorskip("torch")
    from minicpmo_validation.components.c3_fixed_k import fixed_k_merge

    tokens = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4)
    merged = fixed_k_merge(tokens, 3, "uniform_merge")
    assert merged.shape == (1, 3, 4)
    assert torch.allclose(merged[0, 0], tokens[0, :2].mean(dim=0))


def test_annotation_extractors_are_fail_closed() -> None:
    annotation = {
        "events": [
            {
                "interrupt_onset": 3.5,
                "unfinished_mask": [1, 1, 0, 1],
            }
        ]
    }
    assert extract_interrupt_onsets(annotation) == [3.5]
    assert extract_continuation_masks(annotation) == [
        {
            "interrupt_s": 3.5,
            "unfinished_mask": [1.0, 1.0, 0.0, 1.0],
            "source": "annotation",
        }
    ]
    assert extract_continuation_masks({"interrupt_onset": 1.0}) == []
