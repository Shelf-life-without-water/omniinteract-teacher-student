from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from safetensors.torch import load_file

from ..jsonl import read_jsonl


@dataclass
class CaptureStep:
    sample_id: str
    step_index: int
    prefix_start_s: float
    prefix_end_s: float
    is_listen: bool
    text: str
    hidden: Any | None
    logits_indices: Any | None
    logits_values: Any | None
    trace: dict[str, Any] = field(default_factory=dict)

    @property
    def prefix_ms(self) -> int:
        return int(round(self.prefix_end_s * 1000.0))


@dataclass
class CaptureSample:
    sample_id: str
    output_dir: Path
    steps: list[CaptureStep]
    metadata: dict[str, Any]


@dataclass
class ExperimentCache:
    root: Path
    experiment_id: str
    config_hash: str | None
    manifest_sha256: str | None
    samples: dict[str, CaptureSample]


def _portable_output_dir(root: Path, summary: dict[str, Any]) -> Path:
    declared = Path(str(summary.get("output_dir", "")))
    if declared.is_dir():
        return declared
    sample_id = str(summary["sample_id"])
    portable = root / Path(*sample_id.split(":"))
    if portable.is_dir():
        return portable
    # A moved package can still have one unique metadata file with the matching id.
    candidates = []
    for metadata in root.rglob("metadata.json"):
        try:
            payload = json.loads(metadata.read_text(encoding="utf-8"))
            if payload.get("summary", {}).get("sample_id") == sample_id:
                candidates.append(metadata.parent)
        except Exception:
            continue
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(f"Cannot resolve output directory for {sample_id} under {root}")


def load_experiment_cache(root: str | Path, require_captures: bool = True) -> ExperimentCache:
    root = Path(root).expanduser().resolve()
    batch_path = root / "batch_summary.json"
    if not batch_path.is_file():
        raise FileNotFoundError(batch_path)
    batch = json.loads(batch_path.read_text(encoding="utf-8"))
    samples: dict[str, CaptureSample] = {}
    for summary in batch.get("results", []):
        if summary.get("status") != "ok":
            continue
        output_dir = _portable_output_dir(root, summary)
        metadata_path = output_dir / "metadata.json"
        trace_path = output_dir / "experiment_trace.jsonl"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        steps: list[CaptureStep] = []
        for row in read_jsonl(trace_path):
            hidden = indices = values = None
            capture_rel = row.get("capture_path")
            if capture_rel:
                capture = output_dir / capture_rel
                if capture.is_file():
                    tensors = load_file(str(capture))
                    hidden = tensors.get("hidden_state")
                    indices = tensors.get("logits_topk_indices")
                    values = tensors.get("logits_topk_values")
            if require_captures and hidden is None:
                raise FileNotFoundError(
                    f"Missing decision-boundary capture for {summary['sample_id']} step={row['step_index']}"
                )
            steps.append(
                CaptureStep(
                    sample_id=str(summary["sample_id"]),
                    step_index=int(row["step_index"]),
                    prefix_start_s=float(row["physical_prefix_start_s"]),
                    prefix_end_s=float(row["physical_prefix_end_s"]),
                    is_listen=bool(row["is_listen"]),
                    text=str(row.get("text", "")),
                    hidden=hidden,
                    logits_indices=indices,
                    logits_values=values,
                    trace=row,
                )
            )
        steps.sort(key=lambda x: (x.prefix_ms, x.step_index))
        sample_id = str(summary["sample_id"])
        samples[sample_id] = CaptureSample(sample_id, output_dir, steps, metadata)
    return ExperimentCache(
        root=root,
        experiment_id=str(batch.get("experiment_id", root.name)),
        config_hash=batch.get("config_hash"),
        manifest_sha256=batch.get("manifest_sha256"),
        samples=samples,
    )


def align_steps(
    teacher: CaptureSample,
    student: CaptureSample,
    tolerance_ms: int = 1,
) -> list[tuple[CaptureStep, CaptureStep]]:
    teacher_by_ms = {step.prefix_ms: step for step in teacher.steps}
    teacher_times = sorted(teacher_by_ms)
    aligned: list[tuple[CaptureStep, CaptureStep]] = []
    for s in student.steps:
        exact = teacher_by_ms.get(s.prefix_ms)
        if exact is not None:
            aligned.append((exact, s))
            continue
        candidates = [ms for ms in teacher_times if abs(ms - s.prefix_ms) <= tolerance_ms]
        if candidates:
            aligned.append((teacher_by_ms[min(candidates, key=lambda ms: abs(ms - s.prefix_ms))], s))
    return aligned


def common_sample_ids(*caches: ExperimentCache) -> list[str]:
    if not caches:
        return []
    ids = set(caches[0].samples)
    for cache in caches[1:]:
        ids &= set(cache.samples)
    return sorted(ids)


def iter_aligned(
    teacher: ExperimentCache,
    student: ExperimentCache,
    tolerance_ms: int = 1,
) -> Iterable[tuple[str, list[tuple[CaptureStep, CaptureStep]]]]:
    for sample_id in common_sample_ids(teacher, student):
        pairs = align_steps(teacher.samples[sample_id], student.samples[sample_id], tolerance_ms)
        if pairs:
            yield sample_id, pairs
