from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ..manifest import locate_data_root


def _run(command: list[str], cwd: Path, env: dict[str, str], dry_run: bool) -> dict[str, Any]:
    if dry_run:
        return {"command": command, "cwd": str(cwd), "returncode": 0, "dry_run": True}
    result = subprocess.run(command, cwd=cwd, env=env, text=True, capture_output=True)
    row = {
        "command": command,
        "cwd": str(cwd),
        "returncode": result.returncode,
        "stdout_tail": result.stdout[-8000:],
        "stderr_tail": result.stderr[-8000:],
    }
    if result.returncode != 0:
        raise RuntimeError(json.dumps(row, ensure_ascii=False, indent=2))
    return row


def ensure_dataset_link(omniinteract_repo: Path, dataset_root: Path) -> Path:
    data_root = locate_data_root(dataset_root)
    target = omniinteract_repo / "data"
    if target.is_symlink() and target.resolve() == data_root:
        return target
    if target.exists():
        try:
            existing = locate_data_root(target)
            if existing == data_root:
                return target
        except Exception:
            pass
        raise FileExistsError(
            f"{target} already exists and does not resolve to {data_root}. "
            "Move it manually; the reproducibility wrapper will not delete data."
        )
    target.symlink_to(data_root, target_is_directory=True)
    return target


def evaluate_official(
    experiment_root: str | Path,
    omniinteract_repo: str | Path,
    dataset_root: str | Path,
    asr_model: str | Path,
    align_model: str | Path,
    gpu_ids: str = "0",
    num_workers: int = 1,
    judge_api_url: str | None = None,
    judge_api_model: str | None = None,
    judge_api_key: str | None = None,
    skip_existing: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    root = Path(experiment_root).resolve()
    repo = Path(omniinteract_repo).resolve()
    if not (repo / "eval/run_eval.py").is_file():
        raise FileNotFoundError(f"OmniInteract evaluator missing under {repo}")
    ensure_dataset_link(repo, Path(dataset_root))
    batch = root / "batch_summary.json"
    if not batch.is_file():
        raise FileNotFoundError(batch)
    asr_path = Path(asr_model).resolve()
    align_path = Path(align_model).resolve()
    if not asr_path.exists():
        raise FileNotFoundError(f"ASR model not found: {asr_path}")
    if not align_path.exists():
        raise FileNotFoundError(f"Forced aligner model not found: {align_path}")
    payload = json.loads(batch.read_text(encoding="utf-8"))
    ok_rows = [row for row in payload.get("results", []) if row.get("status") == "ok"]
    if not ok_rows:
        raise ValueError(f"No successful samples in {batch}")
    missing_outputs = []
    for row in ok_rows:
        sample_dir = Path(str(row.get("output_dir", "")))
        missing = [name for name in ["output.wav", "wav_transcript.json"] if not (sample_dir / name).is_file()]
        if missing:
            missing_outputs.append({"output_dir": str(sample_dir), "missing": missing})
    if missing_outputs:
        raise FileNotFoundError(
            "Official evaluation inputs are incomplete: "
            + json.dumps(missing_outputs[:20], ensure_ascii=False)
        )
    env = os.environ.copy()
    if judge_api_url:
        env["JUDGE_API_URL"] = judge_api_url
    if judge_api_model:
        env["JUDGE_API_MODEL"] = judge_api_model
    if judge_api_key:
        env["JUDGE_API_KEY"] = judge_api_key
    if not dry_run:
        required_judge = ["JUDGE_API_URL", "JUDGE_API_MODEL", "JUDGE_API_KEY"]
        missing_judge = [name for name in required_judge if not env.get(name)]
        if missing_judge:
            raise OSError(
                "Official IA-QTF1/NCCS scoring requires a pinned judge endpoint/model/key; "
                f"missing {missing_judge}."
            )
    commands = []
    prep = [
        shutil.which("python") or "python",
        str(repo / "eval/data_prep/data_prep_batch.py"),
        "--batch_summary_json",
        str(batch),
        "--output_root",
        str(root),
        "--asr_model",
        str(asr_path),
        "--align_model",
        str(align_path),
        "--gpu_ids",
        gpu_ids,
        "--num_workers",
        str(num_workers),
        "--summary_json",
        str(root / "data_prep_batch_summary.json"),
        "--fail_fast",
    ]
    if skip_existing:
        pass
    commands.append(_run(prep, repo, env, dry_run))
    out_dir = root / "unified_eval"
    evaluate = [
        shutil.which("python") or "python",
        str(repo / "eval/run_eval.py"),
        "--batch_summary_json",
        str(batch),
        "--output_root",
        str(root),
        "--model_json_name",
        "precise_truncation.json",
        "--out_dir",
        str(out_dir),
        "--num_workers",
        str(num_workers),
    ]
    if skip_existing:
        evaluate.append("--skip_existing")
    commands.append(_run(evaluate, repo, env, dry_run))
    summary_candidates = [
        out_dir / "unified_eval_summary.json",
        root / "unified_eval_summary.json",
    ]
    summary = None
    for path in summary_candidates:
        if path.is_file():
            summary = json.loads(path.read_text(encoding="utf-8"))
            break
    report = {
        "experiment_root": str(root),
        "commands": commands,
        "summary_path": str(path) if summary is not None else None,
        "summary": summary,
        "dry_run": dry_run,
    }
    (root / "official_eval_run.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
