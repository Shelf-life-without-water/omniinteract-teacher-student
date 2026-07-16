from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from .cache import align_steps, common_sample_ids, load_experiment_cache
from .losses import (
    cross_av_loss,
    fixed_random_projection,
    joint_increment,
    sparse_conditional_kl,
)


def _scalar(value: Any) -> float:
    try:
        return float(value.detach().cpu())
    except AttributeError:
        return float(value)


def _hidden(step: Any) -> Any:
    hidden = step.hidden.float()
    while hidden.ndim > 1 and hidden.shape[0] == 1:
        hidden = hidden.squeeze(0)
    return hidden


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    numeric: dict[str, list[float]] = {}
    for row in rows:
        for key, value in row.items():
            if isinstance(value, int | float) and key not in {"prefix_ms", "step_index"}:
                numeric.setdefault(key, []).append(float(value))
    return {
        key: {
            "mean": mean(values),
            "min": min(values),
            "max": max(values),
            "count": len(values),
        }
        for key, values in numeric.items()
        if values
    }


def pair_probe(
    teacher_root: str | Path,
    student_root: str | Path,
    output_path: str | Path,
    tolerance_ms: int = 1,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    teacher = load_experiment_cache(teacher_root)
    student = load_experiment_cache(student_root)
    rows: list[dict[str, Any]] = []
    per_sample: dict[str, Any] = {}
    for sample_id in common_sample_ids(teacher, student):
        pairs = align_steps(teacher.samples[sample_id], student.samples[sample_id], tolerance_ms)
        sample_rows = []
        t_states, s_states = [], []
        for t, s in pairs:
            th, sh = _hidden(t), _hidden(s)
            state = F.mse_loss(sh, th)
            kl = sparse_conditional_kl(
                t.logits_indices, t.logits_values, s.logits_indices, s.logits_values
            )
            row = {
                "sample_id": sample_id,
                "prefix_ms": s.prefix_ms,
                "state_mse": _scalar(state),
                "topk_conditional_kl": _scalar(kl),
                "action_divergence": float(t.is_listen != s.is_listen),
            }
            rows.append(row)
            sample_rows.append(row)
            t_states.append(th)
            s_states.append(sh)
        innovation = None
        partition = None
        if len(t_states) >= 2:
            t_tensor, s_tensor = torch.stack(t_states), torch.stack(s_states)
            innovation = F.mse_loss(s_tensor[1:] - s_tensor[:-1], t_tensor[1:] - t_tensor[:-1])
            # Aligned teacher endpoints make the coarse transition directly comparable.
            partition = F.mse_loss(s_tensor[1:] - s_tensor[:-1], t_tensor[1:] - t_tensor[:-1])
        per_sample[sample_id] = {
            "aligned_steps": len(pairs),
            "innovation_mse": _scalar(innovation) if innovation is not None else None,
            "partition_endpoint_mse": _scalar(partition) if partition is not None else None,
            "metrics": _aggregate(sample_rows),
        }
    report = {
        "kind": "teacher_student_pair_probe",
        "teacher": teacher.experiment_id,
        "student": student.experiment_id,
        "teacher_manifest_sha256": teacher.manifest_sha256,
        "student_manifest_sha256": student.manifest_sha256,
        "warning": "topk_conditional_kl is conditional on captured support, not exact full-vocabulary KL",
        "aggregate": _aggregate(rows),
        "per_sample": per_sample,
        "rows": rows,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report



def partition_consistency_probe(
    teacher_root: str | Path,
    fine_student_root: str | Path,
    coarse_student_root: str | Path,
    output_path: str | Path,
    tolerance_ms: int = 1,
) -> dict[str, Any]:
    """Compare Φ_delta∘Φ_delta with Φ_2delta on identical physical prefixes."""
    import torch.nn.functional as F

    teacher = load_experiment_cache(teacher_root)
    fine = load_experiment_cache(fine_student_root)
    coarse = load_experiment_cache(coarse_student_root)
    rows: list[dict[str, Any]] = []
    per_sample: dict[str, Any] = {}
    for sample_id in common_sample_ids(teacher, fine, coarse):
        t_map = {step.prefix_ms: step for step in teacher.samples[sample_id].steps}
        f_map = {step.prefix_ms: step for step in fine.samples[sample_id].steps}
        c_steps = coarse.samples[sample_id].steps
        aligned = []
        for c in c_steps:
            candidates_t = [ms for ms in t_map if abs(ms - c.prefix_ms) <= tolerance_ms]
            candidates_f = [ms for ms in f_map if abs(ms - c.prefix_ms) <= tolerance_ms]
            if candidates_t and candidates_f:
                t = t_map[min(candidates_t, key=lambda ms: abs(ms - c.prefix_ms))]
                f = f_map[min(candidates_f, key=lambda ms: abs(ms - c.prefix_ms))]
                aligned.append((t, f, c))
        sample_rows = []
        for index, (t, f, c) in enumerate(aligned):
            th, fh, ch = _hidden(t), _hidden(f), _hidden(c)
            row = {
                "sample_id": sample_id,
                "prefix_ms": c.prefix_ms,
                "fine_coarse_state_mse": _scalar(F.mse_loss(fh, ch)),
                "teacher_fine_state_mse": _scalar(F.mse_loss(fh, th)),
                "teacher_coarse_state_mse": _scalar(F.mse_loss(ch, th)),
                "fine_coarse_action_divergence": float(f.is_listen != c.is_listen),
            }
            if index > 0:
                prev_t, prev_f, prev_c = aligned[index - 1]
                fine_composed = fh - _hidden(prev_f)
                coarse_update = ch - _hidden(prev_c)
                teacher_update = th - _hidden(prev_t)
                row["partition_composition_mse"] = _scalar(F.mse_loss(coarse_update, fine_composed))
                row["fine_innovation_teacher_mse"] = _scalar(F.mse_loss(fine_composed, teacher_update))
                row["coarse_innovation_teacher_mse"] = _scalar(F.mse_loss(coarse_update, teacher_update))
            rows.append(row)
            sample_rows.append(row)
        t_onset = teacher.samples[sample_id].metadata.get("summary", {}).get("first_speak_s")
        f_onset = fine.samples[sample_id].metadata.get("summary", {}).get("first_speak_s")
        c_onset = coarse.samples[sample_id].metadata.get("summary", {}).get("first_speak_s")
        per_sample[sample_id] = {
            "aligned_prefixes": len(aligned),
            "teacher_first_speak_s": t_onset,
            "fine_first_speak_s": f_onset,
            "coarse_first_speak_s": c_onset,
            "fine_coarse_onset_gap_s": (abs(float(f_onset) - float(c_onset)) if f_onset is not None and c_onset is not None else None),
            "metrics": _aggregate(sample_rows),
        }
    report = {
        "kind": "partition_consistency_probe",
        "definition": "fine path endpoint after repeated delta updates versus one coarse 2delta update at the same physical prefix",
        "teacher": teacher.experiment_id,
        "fine_student": fine.experiment_id,
        "coarse_student": coarse.experiment_id,
        "manifests_equal": len({teacher.manifest_sha256, fine.manifest_sha256, coarse.manifest_sha256}) == 1,
        "aggregate": _aggregate(rows),
        "per_sample": per_sample,
        "rows": rows,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report

def balanced_av_probe(
    teacher_av_root: str | Path,
    teacher_a_root: str | Path,
    teacher_v_root: str | Path,
    student_av_root: str | Path,
    student_a_root: str | Path,
    student_v_root: str | Path,
    output_path: str | Path,
    tolerance_ms: int = 1,
) -> dict[str, Any]:
    import torch.nn.functional as F

    caches = [
        load_experiment_cache(path)
        for path in [
            teacher_av_root,
            teacher_a_root,
            teacher_v_root,
            student_av_root,
            student_a_root,
            student_v_root,
        ]
    ]
    t_av, t_a, t_v, s_av, s_a, s_v = caches
    rows = []
    for sample_id in common_sample_ids(*caches):
        maps = []
        for cache in caches:
            maps.append({step.prefix_ms: step for step in cache.samples[sample_id].steps})
        common_times = sorted(set.intersection(*(set(m) for m in maps)))
        for ms in common_times:
            values = [_hidden(m[ms]) for m in maps]
            tav, ta, tv, sav, sa, sv = values
            cross = cross_av_loss(sav, sa, sv, tav, ta, tv)
            teacher_joint_norm = joint_increment(tav, ta, tv).norm()
            student_joint_norm = joint_increment(sav, sa, sv).norm()
            rows.append(
                {
                    "sample_id": sample_id,
                    "prefix_ms": ms,
                    "cross_av_mse": _scalar(cross),
                    "teacher_joint_norm": _scalar(teacher_joint_norm),
                    "student_joint_norm": _scalar(student_joint_norm),
                    "av_audio_distance": _scalar(F.mse_loss(sav, sa)),
                    "av_visual_distance": _scalar(F.mse_loss(sav, sv)),
                }
            )
    report = {
        "kind": "balanced_av_probe",
        "experiments": [cache.experiment_id for cache in caches],
        "aggregate": _aggregate(rows),
        "rows": rows,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def plan_proxy_probe(
    teacher_root: str | Path,
    student_root: str | Path,
    output_path: str | Path,
    projection_dim: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from .losses import causal_plan_targets

    teacher = load_experiment_cache(teacher_root)
    student = load_experiment_cache(student_root)
    rows = []
    for sample_id in common_sample_ids(teacher, student):
        pairs = align_steps(teacher.samples[sample_id], student.samples[sample_id])
        if not pairs:
            continue
        t = torch.stack([_hidden(pair[0]) for pair in pairs])
        s = torch.stack([_hidden(pair[1]) for pair in pairs])
        projection = fixed_random_projection(t.shape[-1], projection_dim, seed, t.device)
        t_slots = causal_plan_targets(t, projection)
        s_slots = causal_plan_targets(s, projection)
        for i, pair in enumerate(pairs):
            rows.append(
                {
                    "sample_id": sample_id,
                    "prefix_ms": pair[1].prefix_ms,
                    "causal_plan_proxy_mse": _scalar(F.mse_loss(s_slots[i], t_slots[i])),
                }
            )
    report = {
        "kind": "causal_plan_proxy_probe",
        "definition": "four causal hidden summaries projected by a fixed seeded orthogonal map",
        "aggregate": _aggregate(rows),
        "rows": rows,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def continuation_proxy_probe(
    cache_root: str | Path,
    output_path: str | Path,
    recovery_window_s: float = 2.0,
) -> dict[str, Any]:
    import torch.nn.functional as F

    cache = load_experiment_cache(cache_root)
    rows = []
    for sample in cache.samples.values():
        onsets = sample.metadata.get("interrupt_onsets", [])
        for onset in onsets:
            before = [step for step in sample.steps if step.prefix_end_s <= float(onset)]
            after = [
                step
                for step in sample.steps
                if step.prefix_end_s >= float(onset) + float(recovery_window_s)
            ]
            if not before or not after:
                continue
            b, a = before[-1], after[0]
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "interrupt_s": float(onset),
                    "before_prefix_ms": b.prefix_ms,
                    "after_prefix_ms": a.prefix_ms,
                    "continuation_drift_mse": _scalar(F.mse_loss(_hidden(b), _hidden(a))),
                    "resumed_speaking": float(not a.is_listen),
                }
            )
    report = {
        "kind": "continuation_proxy_probe",
        "warning": "This diagnostic does not replace official NCCS; use the upstream OmniInteract evaluator.",
        "aggregate": _aggregate(rows),
        "rows": rows,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
