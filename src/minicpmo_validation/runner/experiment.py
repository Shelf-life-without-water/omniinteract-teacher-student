from __future__ import annotations

import contextlib
import json
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from ..annotation import (
    extract_continuation_masks,
    extract_interrupt_onsets,
    interval_contains,
    load_annotation,
)
from ..backends import create_backend
from ..hooks.timing import measured_ms
from ..jsonl import write_jsonl
from ..manifest import load_manifest, locate_data_root, sha256_file
from ..media import CausalMediaStream
from ..reproducibility import set_seed, write_environment
from ..schemas import SampleSummary, StepTrace
from .output_writer import SampleOutputWriter


def _official_output_name(record: Any) -> Path:
    """Mirror OmniInteract's upstream output naming for evaluator compatibility."""
    rel = Path(record.video_path)
    subset = record.subset
    if subset == "1qna":
        parts = list(rel.parts)
        try:
            start = parts.index("videos_bench") + 1
            local = Path(*parts[start:]).with_suffix("")
        except ValueError:
            local = rel.with_suffix("")
    else:
        parts = list(rel.parts)
        try:
            start = parts.index(subset) + 1
            local = Path(*parts[start:]).with_suffix("")
        except ValueError:
            local = rel.with_suffix("")
    return Path(subset) / local.as_posix().replace("/", "__")


def _apply_modality(audio: np.ndarray, frames: list[Any], modality: str) -> tuple[np.ndarray, list[Any]]:
    """Apply a modality ablation without changing the physical prefix timeline.

    A-only uses same-sized black null frames rather than deleting visual positions;
    V-only keeps an equally long zero waveform. This prevents sequence-length and
    packet-count changes from becoming hidden confounders in C2.
    """
    if modality == "av":
        return audio, frames
    if modality == "a_only":
        null_frames = []
        for frame in frames:
            try:
                from PIL import Image

                null_frames.append(Image.new("RGB", frame.size, color=(0, 0, 0)))
            except Exception:
                null_frames.append(frame)
        return audio, null_frames
    if modality == "v_only":
        return np.zeros_like(audio), frames
    raise ValueError(f"Unsupported input modality: {modality}")


def _capture_step(output_dir: Path, step_index: int, result: Any, metadata: dict[str, str]) -> str | None:
    tensors = {}
    for key in ["hidden_state", "logits_topk_indices", "logits_topk_values"]:
        value = getattr(result, key, None)
        if value is not None:
            try:
                import torch

                if torch.is_tensor(value):
                    tensors[key] = value.detach().cpu()
            except ImportError:
                pass
    if not tensors:
        return None
    capture_dir = output_dir / "captures"
    capture_dir.mkdir(parents=True, exist_ok=True)
    path = capture_dir / f"{step_index:06d}.safetensors"
    from safetensors.torch import save_file

    save_file(tensors, str(path), metadata=metadata)
    return str(path.relative_to(output_dir))


def _warmup_backend(config: Any, backend: Any, record: Any, data_root: Path) -> dict[str, Any]:
    warmup = config.runtime.get("warmup", {})
    if not bool(warmup.get("enabled", False)):
        return {"enabled": False, "steps": 0}
    steps = max(1, int(warmup.get("synthetic_steps", 2)))
    video_path, annotation_path = record.resolve(data_root)
    annotation = load_annotation(annotation_path)
    stream = CausalMediaStream(
        video_path,
        packet_ms=config.stream.audio_packet_ms,
        video_fps=config.stream.video_fps,
        audio_sample_rate=config.stream.input_audio_sample_rate,
        max_frame_edge=int(config.runtime["max_frame_edge"]),
        pad_final_audio_chunk=config.stream.pad_final_audio_chunk,
    )
    completed = 0
    backend.start_sample(record, annotation)
    try:
        for packet in stream:
            audio, frames = _apply_modality(packet.audio, packet.frames, config.stream.modality)
            backend.step(audio, frames, packet.start_s, packet.end_s, interrupt=False)
            completed += 1
            if completed >= steps:
                break
    finally:
        backend.end_sample()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass
    return {"enabled": True, "steps": completed, "sample_id": record.sample_id}


def run_experiment(
    config: Any,
    overwrite: bool = False,
    continue_on_error: bool = False,
    limit: int | None = None,
    manifest_path_override: str | Path | None = None,
    output_root_override: str | Path | None = None,
    dataset_root_override: str | Path | None = None,
    enforce_selection_count: bool = True,
) -> dict[str, Any]:
    if config.mode not in {"inference", "parallel_inference"}:
        raise ValueError(
            f"{config.experiment_id} has mode={config.mode}. Use probe-distill/train-adapter; "
            "do not report an untrained KD configuration as inference."
        )
    if config.mode == "parallel_inference":
        raise ValueError("Use run-parallel for C7 parallel mode")
    seed = int(config.reproducibility["seed"])
    set_seed(
        seed,
        bool(config.reproducibility.get("deterministic_algorithms", False)),
        bool(config.reproducibility.get("allow_tf32", False)),
    )
    primary_manifest_path = Path(
        config.paths.manifests[config.benchmark["primary_manifest_key"]]
    ).expanduser().resolve()
    manifest_path = (
        Path(manifest_path_override).expanduser().resolve()
        if manifest_path_override
        else primary_manifest_path
    )
    if enforce_selection_count and manifest_path != primary_manifest_path:
        raise ValueError(
            "Primary experiments must use the single locked manifest configured by "
            f"benchmark.primary_manifest_key: {primary_manifest_path}. "
            "Use --allow-nonprimary-manifest only for explicitly separate calibration/training runs."
        )
    manifest = load_manifest(manifest_path)
    if limit:
        manifest = manifest[:limit]
    if enforce_selection_count and not limit:
        expected_count = int(config.benchmark["selection_count"])
        if len(manifest) != expected_count:
            raise ValueError(
                f"Primary manifest must contain exactly {expected_count} samples; found {len(manifest)}"
            )
        expected_quotas = {
            str(key): int(value)
            for key, value in config.benchmark.get("subset_quotas", {}).items()
        }
        actual_quotas: dict[str, int] = {}
        for record in manifest:
            actual_quotas[record.subset] = actual_quotas.get(record.subset, 0) + 1
        if expected_quotas and actual_quotas != expected_quotas:
            raise ValueError(
                f"Primary manifest subset quotas must be {expected_quotas}; found {actual_quotas}"
            )
    manifest_hash = sha256_file(manifest_path)
    if dataset_root_override is not None:
        candidate_root = Path(dataset_root_override).expanduser().resolve()
        try:
            data_root = locate_data_root(candidate_root)
        except FileNotFoundError:
            # Custom KD data may already be a manifest-relative root rather than a
            # full OmniInteract release. Validation manifests still use locate_data_root.
            data_root = candidate_root
    else:
        data_root = locate_data_root(config.paths.datasets["omniinteract"])
    outputs_root = Path(output_root_override) if output_root_override else config.paths.outputs
    experiment_root = outputs_root / config.experiment_id
    experiment_root.mkdir(parents=True, exist_ok=True)
    (experiment_root / "resolved_config.json").write_text(
        json.dumps(config.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_environment(experiment_root / "environment.json")

    backend = create_backend(config)
    backend.load()
    warmup_report = _warmup_backend(config, backend, manifest[0], data_root) if manifest else {"enabled": False, "steps": 0}
    summaries: list[SampleSummary] = []
    try:
        for item_index, record in enumerate(manifest, 1):
            output_dir = experiment_root / _official_output_name(record)
            done_path = output_dir / ".done.json"
            if output_dir.exists() and overwrite:
                shutil.rmtree(output_dir)
            if done_path.is_file() and not overwrite:
                done = json.loads(done_path.read_text(encoding="utf-8"))
                if done.get("config_hash") == config.config_hash:
                    metadata_path = output_dir / "metadata.json"
                    if metadata_path.is_file():
                        prior = json.loads(metadata_path.read_text(encoding="utf-8"))
                        same_manifest = prior.get("manifest_sha256") == manifest_hash
                        prior_record = prior.get("record", {})
                        same_sample = prior_record.get("sample_id") == record.sample_id
                        same_video = (
                            not record.video_sha256
                            or prior_record.get("video_sha256") == record.video_sha256
                        )
                        if same_manifest and same_sample and same_video:
                            summaries.append(SampleSummary.model_validate(prior["summary"]))
                            continue
                        raise RuntimeError(
                            f"Existing result has matching config but a different manifest/sample: {output_dir}. "
                            "Use --overwrite; cross-manifest reuse is forbidden."
                        )
                raise RuntimeError(
                    f"Existing result has a different config hash: {output_dir}. "
                    "Use --overwrite; mixed configurations are forbidden."
                )
            video_path, annotation_path = record.resolve(data_root)
            annotation = load_annotation(annotation_path)
            interrupt_onsets = extract_interrupt_onsets(annotation)
            continuation_masks = extract_continuation_masks(annotation)
            stream = CausalMediaStream(
                video_path,
                packet_ms=config.stream.audio_packet_ms,
                video_fps=config.stream.video_fps,
                audio_sample_rate=config.stream.input_audio_sample_rate,
                max_frame_edge=int(config.runtime["max_frame_edge"]),
                pad_final_audio_chunk=config.stream.pad_final_audio_chunk,
            )
            writer = SampleOutputWriter(
                output_dir,
                config.stream.output_audio_sample_rate,
                stream.duration_s,
                config.config_hash,
            )
            started = time.perf_counter()
            first_speak: float | None = None
            try:
                backend.start_sample(record, annotation)
                for packet in stream:
                    interrupt = interval_contains(interrupt_onsets, packet.start_s, packet.end_s)
                    input_audio, input_frames = _apply_modality(
                        packet.audio, packet.frames, config.stream.modality
                    )
                    with measured_ms(bool(config.runtime["timing"]["cuda_synchronize"])) as timer:
                        result = backend.step(
                            input_audio,
                            input_frames,
                            packet.start_s,
                            packet.end_s,
                            interrupt=interrupt,
                        )
                    if not result.is_listen and first_speak is None:
                        first_speak = packet.start_s
                    capture_path = _capture_step(
                        output_dir,
                        packet.index,
                        result,
                        {
                            "sample_id": record.sample_id,
                            "experiment_id": config.experiment_id,
                            "prefix_end_s": f"{packet.end_s:.6f}",
                            "config_hash": config.config_hash,
                        },
                    )
                    latency = dict(result.cost)
                    latency["step_wall_ms"] = timer["elapsed"]
                    memory = getattr(result, "gpu_memory", {}) or {}
                    trace = StepTrace(
                        experiment_id=config.experiment_id,
                        sample_id=record.sample_id,
                        step_index=packet.index,
                        physical_prefix_start_s=packet.start_s,
                        physical_prefix_end_s=packet.end_s,
                        audio_packet_ms=config.stream.audio_packet_ms,
                        video_fps=config.stream.video_fps,
                        input_modality=config.stream.modality,
                        frame_timestamps_s=packet.frame_timestamps_s,
                        is_listen=result.is_listen,
                        text=result.text,
                        end_of_turn=result.end_of_turn,
                        audio_samples=len(result.audio_waveform) if result.audio_waveform is not None else 0,
                        kv_cache_length=result.kv_cache_length,
                        av_token_count=result.av_token_count,
                        vision_encoder_calls=next(
                            (
                                int(e.get("calls"))
                                for e in result.component_events
                                if e.get("component") == "c4_feature_reuse" and e.get("calls") is not None
                            ),
                            None,
                        ),
                        feature_reused=next(
                            (
                                bool(e.get("reuse"))
                                for e in result.component_events
                                if e.get("component") == "c4_feature_reuse"
                            ),
                            None,
                        ),
                        latency_ms=latency,
                        memory_bytes=memory,
                        component_events=result.component_events,
                        capture_path=capture_path,
                    )
                    writer.add(trace, result.audio_waveform)
                elapsed = time.perf_counter() - started
                peak = max(
                    (t.memory_bytes.get("max_allocated", 0) for t in writer.traces), default=0
                ) or None
                summary = SampleSummary(
                    experiment_id=config.experiment_id,
                    sample_id=record.sample_id,
                    video_path=str(video_path),
                    output_dir=str(output_dir),
                    duration_s=stream.duration_s,
                    num_steps=len(writer.traces),
                    first_speak_s=first_speak,
                    total_wall_s=elapsed,
                    realtime_factor=elapsed / max(stream.duration_s, 1e-6),
                    peak_gpu_memory_bytes=peak,
                    status="ok",
                )
                metadata = {
                    "summary": summary.model_dump(mode="json"),
                    "record": record.model_dump(mode="json"),
                    "manifest_sha256": manifest_hash,
                    "config_hash": config.config_hash,
                    "backend": backend.metadata(),
                    "interrupt_onsets": interrupt_onsets,
                    "continuation_masks": continuation_masks,
                    "item_index": item_index,
                    "warmup": warmup_report,
                }
                writer.finalize(metadata)
                summaries.append(summary)
            except Exception as exc:
                with contextlib.suppress(Exception):
                    backend.end_sample()
                summary = SampleSummary(
                    experiment_id=config.experiment_id,
                    sample_id=record.sample_id,
                    video_path=str(video_path),
                    output_dir=str(output_dir),
                    duration_s=stream.duration_s,
                    num_steps=len(writer.traces),
                    total_wall_s=time.perf_counter() - started,
                    realtime_factor=(time.perf_counter() - started) / max(stream.duration_s, 1e-6),
                    status="failed",
                    error=str(exc),
                )
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "error.json").write_text(
                    json.dumps(
                        {"summary": summary.model_dump(mode="json"), "traceback": traceback.format_exc()},
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                summaries.append(summary)
                if not continue_on_error:
                    raise
            else:
                backend.end_sample()
    finally:
        backend.close()

    result_rows = [s.model_dump(mode="json") for s in summaries]
    batch = {
        "experiment_id": config.experiment_id,
        "config_hash": config.config_hash,
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "warmup": warmup_report,
        "results": result_rows,
        "summary": {
            "total": len(result_rows),
            "ok": sum(r["status"] == "ok" for r in result_rows),
            "failed": sum(r["status"] == "failed" for r in result_rows),
        },
    }
    (experiment_root / "batch_summary.json").write_text(
        json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_jsonl(experiment_root / "summary.jsonl", result_rows)
    return batch
