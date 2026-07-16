from __future__ import annotations

import json
from pathlib import Path

from minicpmo_validation.config import resolve_experiment
from minicpmo_validation.jsonl import write_jsonl
from minicpmo_validation.runner.experiment import run_experiment


def test_mock_runner_emits_complete_artifacts(tmp_path: Path, tiny_av_video: Path, monkeypatch) -> None:
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("FD_ROOT", str(tmp_path / "storage"))
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    video = dataset / "sample.mp4"
    video.write_bytes(tiny_av_video.read_bytes())
    annotation = dataset / "sample.json"
    annotation.write_text(json.dumps({"events": []}), encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(
        manifest,
        [
            {
                "ordinal": 1,
                "sample_id": "1q1a:sample",
                "subset": "1q1a",
                "video_path": "sample.mp4",
                "annotation_path": "sample.json",
            }
        ],
    )
    config = resolve_experiment(
        repo / "configs/protocol.yaml",
        repo / "configs/experiments/baseline.yaml",
        repo / "configs/paths.example.yaml",
        backend_override="mock",
    )
    output = tmp_path / "outputs"
    result = run_experiment(
        config,
        overwrite=True,
        manifest_path_override=manifest,
        output_root_override=output,
        dataset_root_override=dataset,
        enforce_selection_count=False,
    )
    assert result["summary"] == {"total": 1, "ok": 1, "failed": 0}
    root = output / "baseline"
    assert (root / "batch_summary.json").is_file()
    sample_dirs = list(root.rglob("metadata.json"))
    assert len(sample_dirs) == 1
    sample_root = sample_dirs[0].parent
    for name in [
        "output.wav",
        "experiment_trace.jsonl",
        "model_output.jsonl",
        "responses.jsonl",
        "wav_transcript.json",
        ".done.json",
    ]:
        assert (sample_root / name).is_file(), name
