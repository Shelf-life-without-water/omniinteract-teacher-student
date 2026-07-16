from __future__ import annotations

import difflib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ..jsonl import read_jsonl


def _response_text(output_dir: Path) -> str:
    path = output_dir / "responses.jsonl"
    if not path.is_file():
        return ""
    return " ".join(str(row.get("text", "")) for row in read_jsonl(path)).strip()


def _resolve_dir(root: Path, row: dict[str, Any]) -> Path:
    path = Path(str(row.get("output_dir", "")))
    if path.is_dir():
        return path
    sample_id = str(row["sample_id"])
    for metadata in root.rglob("metadata.json"):
        try:
            payload = json.loads(metadata.read_text(encoding="utf-8"))
            if payload.get("summary", {}).get("sample_id") == sample_id:
                return metadata.parent
        except Exception:
            continue
    raise FileNotFoundError(sample_id)


def run_parallel_processes(
    repo_root: str | Path,
    protocol: str | Path,
    paths: str | Path,
    fast_experiment: str | Path,
    slow_experiment: str | Path,
    parallel_id: str,
    output_root: str | Path,
    fast_gpu: str = "0",
    slow_gpu: str = "1",
    overwrite: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run fast and slow branches concurrently on separate visible GPUs.

    This is the report's minimum C7 validation. It measures non-blocking overlap and
    fast/slow answer disagreement; it does not pretend that a trained latent handoff is
    present. A future handoff module can consume the stored slow captures.
    """
    repo = Path(repo_root).resolve()
    root = Path(output_root).resolve() / parallel_id
    branches = root / "branches"
    fast_root, slow_root = branches / "fast", branches / "slow"
    root.mkdir(parents=True, exist_ok=True)

    def command(experiment: str | Path, branch_root: Path) -> list[str]:
        cmd = [
            sys.executable,
            "-m",
            "minicpmo_validation.cli",
            "run",
            "--protocol",
            str(Path(protocol).resolve()),
            "--paths",
            str(Path(paths).resolve()),
            "--experiment",
            str(Path(experiment).resolve()),
            "--output-root",
            str(branch_root),
        ]
        if overwrite:
            cmd.append("--overwrite")
        if limit is not None:
            cmd += ["--limit", str(limit)]
        return cmd

    jobs = []
    for name, gpu, experiment, branch_root in [
        ("fast", fast_gpu, fast_experiment, fast_root),
        ("slow", slow_gpu, slow_experiment, slow_root),
    ]:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        log_path = root / f"{name}.log"
        log = log_path.open("w", encoding="utf-8")
        start = time.time()
        process = subprocess.Popen(command(experiment, branch_root), cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
        jobs.append({"name": name, "gpu": gpu, "process": process, "start": start, "log": log, "log_path": log_path})
    for job in jobs:
        job["returncode"] = job["process"].wait()
        job["end"] = time.time()
        job["log"].close()
    failures = [job for job in jobs if job["returncode"] != 0]
    if failures:
        raise RuntimeError(
            "Parallel branch failed: "
            + ", ".join(f"{j['name']} rc={j['returncode']} log={j['log_path']}" for j in failures)
        )

    fast_config = json.loads((next(fast_root.iterdir()) / "resolved_config.json").read_text(encoding="utf-8"))
    slow_config = json.loads((next(slow_root.iterdir()) / "resolved_config.json").read_text(encoding="utf-8"))
    fast_exp = fast_config["experiment_id"]
    slow_exp = slow_config["experiment_id"]
    fast_batch_root = fast_root / fast_exp
    slow_batch_root = slow_root / slow_exp
    fast_batch = json.loads((fast_batch_root / "batch_summary.json").read_text(encoding="utf-8"))
    slow_batch = json.loads((slow_batch_root / "batch_summary.json").read_text(encoding="utf-8"))
    if fast_batch.get("manifest_sha256") != slow_batch.get("manifest_sha256"):
        raise ValueError("Fast and slow branches used different manifests")
    fast_rows = {row["sample_id"]: row for row in fast_batch["results"]}
    slow_rows = {row["sample_id"]: row for row in slow_batch["results"]}
    if set(fast_rows) != set(slow_rows):
        raise ValueError("Fast and slow branches completed different samples")

    merged_rows = []
    corrections = []
    for sample_id in sorted(fast_rows):
        fast_row, slow_row = fast_rows[sample_id], slow_rows[sample_id]
        fast_dir = _resolve_dir(fast_batch_root, fast_row)
        slow_dir = _resolve_dir(slow_batch_root, slow_row)
        fast_text, slow_text = _response_text(fast_dir), _response_text(slow_dir)
        similarity = difflib.SequenceMatcher(None, fast_text, slow_text).ratio()
        correction = bool(fast_text or slow_text) and similarity < 0.95
        corrections.append(float(correction))
        # Expose the fast branch in the parallel root so the official evaluator can
        # score the latency-preserving output without copying large WAV files.
        relative = fast_dir.relative_to(fast_batch_root)
        link = root / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.exists() or link.is_symlink():
            if link.is_symlink() or link.is_file():
                link.unlink()
            elif link.resolve() != fast_dir.resolve():
                shutil.rmtree(link)
        if not link.exists():
            link.symlink_to(fast_dir, target_is_directory=True)
        merged = dict(fast_row)
        merged["output_dir"] = str(link)
        merged["slow_output_dir"] = str(slow_dir)
        merged["fast_slow_text_similarity"] = similarity
        merged["late_correction"] = correction
        merged_rows.append(merged)

    starts = [float(job["start"]) for job in jobs]
    ends = [float(job["end"]) for job in jobs]
    overlap = max(0.0, min(ends) - max(starts))
    union = max(ends) - min(starts)
    report = {
        "experiment_id": parallel_id,
        "config_hash": None,
        "manifest_sha256": fast_batch.get("manifest_sha256"),
        "results": merged_rows,
        "summary": {
            "total": len(merged_rows),
            "ok": sum(row.get("status") == "ok" for row in merged_rows),
            "failed": sum(row.get("status") != "ok" for row in merged_rows),
            "gpu_overlap_utilization_wall": overlap / union if union > 0 else 0.0,
            "correction_frequency": sum(corrections) / len(corrections) if corrections else 0.0,
        },
        "branches": {
            job["name"]: {
                "gpu": job["gpu"],
                "start": job["start"],
                "end": job["end"],
                "returncode": job["returncode"],
                "log": str(job["log_path"]),
            }
            for job in jobs
        },
        "handoff_status": "not_trained; slow captures retained for later plan-token handoff",
    }
    (root / "batch_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "parallel_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
