from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..jsonl import read_jsonl
from .bootstrap import bootstrap_mean_ci, paired_bootstrap_difference


def _quantiles(values: list[float], qs: list[float]) -> dict[str, float | None]:
    array = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if len(array) == 0:
        return {f"p{int(round(q * 100))}": None for q in qs}
    return {f"p{int(round(q * 100))}": float(np.quantile(array, q)) for q in qs}


def _resolve_output_dir(root: Path, row: dict[str, Any]) -> Path:
    declared = Path(str(row.get("output_dir", "")))
    if declared.is_dir():
        return declared
    sample_id = str(row["sample_id"])
    candidates = list(root.rglob("metadata.json"))
    matches = []
    for metadata in candidates:
        try:
            payload = json.loads(metadata.read_text(encoding="utf-8"))
            if payload.get("summary", {}).get("sample_id") == sample_id:
                matches.append(metadata.parent)
        except Exception:
            pass
    if len(matches) != 1:
        raise FileNotFoundError(f"Cannot resolve sample output {sample_id} under {root}")
    return matches[0]


def sample_metrics(experiment_root: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root = Path(experiment_root).resolve()
    batch = json.loads((root / "batch_summary.json").read_text(encoding="utf-8"))
    rows = []
    for summary in batch.get("results", []):
        if summary.get("status") != "ok":
            continue
        output_dir = _resolve_output_dir(root, summary)
        traces = list(read_jsonl(output_dir / "experiment_trace.jsonl"))
        step_latency = [float(t.get("latency_ms", {}).get("step_wall_ms", np.nan)) for t in traces]
        prefill_latency = [
            float(t.get("latency_ms", {}).get("prefill_wall_ms", np.nan)) for t in traces
        ]
        generate_latency = [
            float(t.get("latency_ms", {}).get("generate_wall_ms", np.nan)) for t in traces
        ]
        token_counts = [float(t["av_token_count"]) for t in traces if t.get("av_token_count") is not None]
        reuse_flags = [bool(t["feature_reused"]) for t in traces if t.get("feature_reused") is not None]
        speaking = [not bool(t.get("is_listen", True)) for t in traces]
        c4_events = [
            event
            for trace in traces
            for event in trace.get("component_events", [])
            if event.get("component") == "c4_feature_reuse"
        ]
        c3_events = [
            event
            for trace in traces
            for event in trace.get("component_events", [])
            if event.get("component") == "c3_fixed_k"
        ]
        last_c4 = c4_events[-1] if c4_events else {}
        last_c3 = c3_events[-1] if c3_events else {}
        duration = float(summary["duration_s"])
        row = {
            "sample_id": summary["sample_id"],
            "duration_s": duration,
            "first_speak_s": summary.get("first_speak_s"),
            "total_wall_s": float(summary["total_wall_s"]),
            "realtime_factor": float(summary["realtime_factor"]),
            "peak_gpu_memory_bytes": summary.get("peak_gpu_memory_bytes"),
            "num_steps": int(summary["num_steps"]),
            "step_latency_mean_ms": float(np.nanmean(step_latency)) if step_latency else None,
            "step_latency_p95_ms": _quantiles(step_latency, [0.95])["p95"],
            "prefill_mean_ms": float(np.nanmean(prefill_latency)) if prefill_latency else None,
            "generate_mean_ms": float(np.nanmean(generate_latency)) if generate_latency else None,
            "av_tokens_mean": float(np.mean(token_counts)) if token_counts else None,
            "av_tokens_per_s": float(np.sum(token_counts) / duration) if token_counts and duration else None,
            "reuse_ratio": float(np.mean(reuse_flags)) if reuse_flags else None,
            "vision_encoder_calls": last_c4.get("calls"),
            "vision_feature_reuses": last_c4.get("reuses"),
            "c3_input_tokens": last_c3.get("input_tokens"),
            "c3_output_tokens": last_c3.get("output_tokens"),
            "speak_step_ratio": float(np.mean(speaking)) if speaking else None,
        }
        rows.append(row)
    return batch, rows


def evaluate_local(
    experiment_root: str | Path,
    output_json: str | Path | None = None,
    quantiles: list[float] | None = None,
    bootstrap_replicates: int = 10000,
    bootstrap_seed: int = 20260716,
) -> dict[str, Any]:
    quantiles = quantiles or [0.5, 0.9, 0.95, 0.99]
    batch, rows = sample_metrics(experiment_root)
    root = Path(experiment_root).resolve()
    metric_names = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if key != "sample_id" and isinstance(value, int | float) and value is not None
        }
    )
    aggregate: dict[str, Any] = {}
    for offset, metric in enumerate(metric_names):
        values = [float(row[metric]) for row in rows if row.get(metric) is not None]
        aggregate[metric] = bootstrap_mean_ci(
            values,
            replicates=bootstrap_replicates,
            seed=bootstrap_seed + offset,
        )
        aggregate[metric]["quantiles"] = _quantiles(values, quantiles)
    report = {
        "experiment_id": batch.get("experiment_id", root.name),
        "config_hash": batch.get("config_hash"),
        "manifest_sha256": batch.get("manifest_sha256"),
        "sample_count": len(rows),
        "bootstrap_replicates": bootstrap_replicates,
        "aggregate": aggregate,
        "per_sample": rows,
    }
    output = Path(output_json) if output_json else root / "local_metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return report


def compare_local(
    reference_root: str | Path,
    candidate_root: str | Path,
    output_json: str | Path,
    bootstrap_replicates: int = 10000,
    seed: int = 20260716,
) -> dict[str, Any]:
    ref_batch, ref_rows = sample_metrics(reference_root)
    cand_batch, cand_rows = sample_metrics(candidate_root)
    if ref_batch.get("manifest_sha256") != cand_batch.get("manifest_sha256"):
        raise ValueError("Cannot compare experiments with different manifest hashes")
    ref = {row["sample_id"]: row for row in ref_rows}
    cand = {row["sample_id"]: row for row in cand_rows}
    if set(ref) != set(cand):
        raise ValueError("Cannot compare experiments with different successful sample sets")
    metrics = sorted(
        set.intersection(
            *[
                {k for k, v in row.items() if k != "sample_id" and isinstance(v, int | float)}
                for row in list(ref.values()) + list(cand.values())
            ]
        )
    )
    differences = {}
    paired_rows = []
    ids = sorted(ref)
    for offset, metric in enumerate(metrics):
        left, right = [], []
        for sample_id in ids:
            a, b = ref[sample_id].get(metric), cand[sample_id].get(metric)
            if a is None or b is None:
                continue
            left.append(float(a))
            right.append(float(b))
            paired_rows.append(
                {
                    "sample_id": sample_id,
                    "metric": metric,
                    "reference": float(a),
                    "candidate": float(b),
                    "difference_candidate_minus_reference": float(b) - float(a),
                }
            )
        differences[metric] = paired_bootstrap_difference(
            left, right, replicates=bootstrap_replicates, seed=seed + offset
        )
    report = {
        "reference": ref_batch.get("experiment_id"),
        "candidate": cand_batch.get("experiment_id"),
        "manifest_sha256": ref_batch.get("manifest_sha256"),
        "paired_sample_count": len(ids),
        "difference_definition": "candidate_minus_reference",
        "metrics": differences,
        "paired_rows": paired_rows,
    }
    output = Path(output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
