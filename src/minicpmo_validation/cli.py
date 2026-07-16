from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .config import load_paths, load_suite, read_yaml, resolve_experiment
from .distill.calibration import calibrate_perception_vector
from .distill.overlap import assert_disjoint_manifests
from .distill.probes import (
    balanced_av_probe,
    continuation_proxy_probe,
    pair_probe,
    partition_consistency_probe,
    plan_proxy_probe,
)
from .distill.trainer import CachedDistillationTrainer, TrainerOptions
from .eval.local import compare_local, evaluate_local
from .eval.official import evaluate_official
from .manifest import verify_manifest, write_locked_manifests
from .runner.experiment import run_experiment
from .runner.parallel import run_parallel_processes

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_show_locals=False)
console = Console()


def _dump(payload: object) -> None:
    console.print_json(json.dumps(payload, ensure_ascii=False, default=str))


@app.command("make-manifest")
def make_manifest(
    paths: Path = typer.Option(..., exists=True, dir_okay=False),
    quota_1q1a: int = typer.Option(15, min=0, help="Number sampled from 1q1a"),
    quota_1q1a_math: int = typer.Option(6, min=0, help="Number sampled from 1q1a_math"),
    quota_1qna: int = typer.Option(4, min=0, help="Number sampled from 1qna"),
    selection_seed: int = typer.Option(42, help="Seed used by stable SHA-256 ranking"),
    hash_mode: str = typer.Option("full", help="full or metadata"),
) -> None:
    cfg = load_paths(paths)
    quotas = {"1q1a": quota_1q1a, "1q1a_math": quota_1q1a_math, "1qna": quota_1qna}
    expected_quotas = {"1q1a": 15, "1q1a_math": 6, "1qna": 4}
    if quotas != expected_quotas:
        raise typer.BadParameter(f"Primary quotas are locked to {expected_quotas}; got {quotas}")
    if selection_seed != 42:
        raise typer.BadParameter(f"Primary selection seed is locked to 42; got {selection_seed}")
    meta = write_locked_manifests(
        cfg.datasets["omniinteract"],
        cfg.manifests["omniinteract_all250"],
        cfg.manifests["omniinteract_stratified25"],
        quotas=quotas,
        selection_seed=selection_seed,
        hash_mode=hash_mode,
        expected_total=250,
    )
    _dump(meta)


@app.command("verify-manifest")
def verify_manifest_command(
    paths: Path = typer.Option(..., exists=True, dir_okay=False),
    manifest_key: str = typer.Option("omniinteract_stratified25"),
    full_hash: bool = typer.Option(False),
) -> None:
    cfg = load_paths(paths)
    errors = verify_manifest(cfg.manifests[manifest_key], cfg.datasets["omniinteract"], full_hash)
    if errors:
        for error in errors:
            console.print(f"[red]{error}[/red]")
        raise typer.Exit(1)
    console.print(f"[green]manifest verified:[/green] {cfg.manifests[manifest_key]}")


@app.command()
def resolve(
    protocol: Path = typer.Option(..., exists=True, dir_okay=False),
    experiment: Path = typer.Option(..., exists=True, dir_okay=False),
    paths: Path = typer.Option(..., exists=True, dir_okay=False),
    backend: str | None = typer.Option(None),
) -> None:
    _dump(resolve_experiment(protocol, experiment, paths, backend).model_dump(mode="json"))


@app.command()
def run(
    protocol: Path = typer.Option(..., exists=True, dir_okay=False),
    experiment: Path = typer.Option(..., exists=True, dir_okay=False),
    paths: Path = typer.Option(..., exists=True, dir_okay=False),
    backend: str | None = typer.Option(None, help="minicpmo or mock"),
    overwrite: bool = typer.Option(False),
    continue_on_error: bool = typer.Option(False),
    limit: int | None = typer.Option(None, min=1),
    manifest: Path | None = typer.Option(None, exists=True, dir_okay=False),
    output_root: Path | None = typer.Option(None),
    dataset_root: Path | None = typer.Option(None, exists=True, file_okay=False),
    allow_nonprimary_manifest: bool = typer.Option(False),
) -> None:
    config = resolve_experiment(protocol, experiment, paths, backend)
    result = run_experiment(
        config,
        overwrite=overwrite,
        continue_on_error=continue_on_error,
        limit=limit,
        manifest_path_override=manifest,
        output_root_override=output_root,
        dataset_root_override=dataset_root,
        enforce_selection_count=not allow_nonprimary_manifest,
    )
    _dump(result["summary"])


@app.command("run-suite")
def run_suite(
    suite: Path = typer.Option(..., exists=True, dir_okay=False),
    backend: str | None = typer.Option(None),
    overwrite: bool = typer.Option(False),
    limit: int | None = typer.Option(None, min=1),
    include_noninference: bool = typer.Option(False),
) -> None:
    payload = load_suite(suite)
    suite_root = Path(payload["_suite_path"]).parent.parent.parent
    protocol = (suite_root / payload["protocol"]).resolve()
    paths = (suite_root / payload["paths"]).resolve()
    table = Table("experiment", "mode", "status")
    for relative in payload.get("experiments", []):
        experiment = (suite_root / relative).resolve()
        raw = read_yaml(experiment)
        mode = raw.get("mode", "inference")
        if mode != "inference":
            table.add_row(raw.get("experiment_id", experiment.stem), str(mode), "skipped: use probe/train")
            if include_noninference:
                console.print(f"[yellow]Non-inference config not executed:[/yellow] {experiment}")
            continue
        config = resolve_experiment(protocol, experiment, paths, backend)
        result = run_experiment(config, overwrite=overwrite, limit=limit)
        table.add_row(config.experiment_id, mode, json.dumps(result["summary"]))
    console.print(table)


@app.command("probe-pair")
def probe_pair(
    teacher_root: Path = typer.Option(..., exists=True, file_okay=False),
    student_root: Path = typer.Option(..., exists=True, file_okay=False),
    output: Path = typer.Option(...),
) -> None:
    _dump(pair_probe(teacher_root, student_root, output)["aggregate"])


@app.command("probe-partition")
def probe_partition(
    teacher_root: Path = typer.Option(..., exists=True, file_okay=False),
    fine_student_root: Path = typer.Option(..., exists=True, file_okay=False),
    coarse_student_root: Path = typer.Option(..., exists=True, file_okay=False),
    output: Path = typer.Option(...),
) -> None:
    _dump(partition_consistency_probe(teacher_root, fine_student_root, coarse_student_root, output)["aggregate"])


@app.command("probe-balanced-av")
def probe_balanced_av(
    teacher_av: Path = typer.Option(..., exists=True, file_okay=False),
    teacher_a: Path = typer.Option(..., exists=True, file_okay=False),
    teacher_v: Path = typer.Option(..., exists=True, file_okay=False),
    student_av: Path = typer.Option(..., exists=True, file_okay=False),
    student_a: Path = typer.Option(..., exists=True, file_okay=False),
    student_v: Path = typer.Option(..., exists=True, file_okay=False),
    output: Path = typer.Option(...),
) -> None:
    _dump(balanced_av_probe(teacher_av, teacher_a, teacher_v, student_av, student_a, student_v, output)["aggregate"])


@app.command("probe-plan")
def probe_plan(
    teacher_root: Path = typer.Option(..., exists=True, file_okay=False),
    student_root: Path = typer.Option(..., exists=True, file_okay=False),
    output: Path = typer.Option(...),
) -> None:
    _dump(plan_proxy_probe(teacher_root, student_root, output)["aggregate"])


@app.command("probe-continuation")
def probe_continuation(
    cache_root: Path = typer.Option(..., exists=True, file_okay=False),
    output: Path = typer.Option(...),
    recovery_window_s: float = typer.Option(2.0, min=0.0),
) -> None:
    _dump(continuation_proxy_probe(cache_root, output, recovery_window_s)["aggregate"])


@app.command("calibrate-s2")
def calibrate_s2(
    baseline_root: Path = typer.Option(..., exists=True, file_okay=False),
    output: Path = typer.Option(...),
    post_interrupt_steps: int = typer.Option(2, min=1),
) -> None:
    _dump(calibrate_perception_vector(baseline_root, output, post_interrupt_steps))


@app.command("check-overlap")
def check_overlap(
    train_manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    heldout_manifest: Path = typer.Option(..., exists=True, dir_okay=False),
) -> None:
    _dump(assert_disjoint_manifests(train_manifest, heldout_manifest))


@app.command("train-adapter")
def train_adapter(
    experiment: Path = typer.Option(..., exists=True, dir_okay=False),
    base_inference: Path = typer.Option(..., exists=True, dir_okay=False),
    teacher_root: Path = typer.Option(..., exists=True, file_okay=False),
    student_root: Path = typer.Option(..., exists=True, file_okay=False),
    model_path: Path = typer.Option(..., exists=True, file_okay=False),
    output_dir: Path = typer.Option(...),
    train_manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    eval_manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    epochs: int = typer.Option(5, min=1),
    learning_rate: float = typer.Option(2e-4, min=1e-8),
    bottleneck_dim: int = typer.Option(256, min=1),
    device: str = typer.Option("cuda:0"),
    max_samples: int | None = typer.Option(None, min=1),
    gradient_accumulation_steps: int = typer.Option(32, min=1),
    early_stopping_patience: int = typer.Option(2, min=1),
    unsafe_allow_overlap: bool = typer.Option(False, hidden=True),
    teacher_a_root: Path | None = typer.Option(None),
    teacher_v_root: Path | None = typer.Option(None),
    student_a_root: Path | None = typer.Option(None),
    student_v_root: Path | None = typer.Option(None),
    student_partition_fine_root: Path | None = typer.Option(None),
) -> None:
    modality_roots = {}
    for key, value in {
        "teacher_a": teacher_a_root,
        "teacher_v": teacher_v_root,
        "student_a": student_a_root,
        "student_v": student_v_root,
        "student_partition_fine": student_partition_fine_root,
    }.items():
        if value is not None:
            modality_roots[key] = value
    options = TrainerOptions(
        epochs=epochs,
        learning_rate=learning_rate,
        bottleneck_dim=bottleneck_dim,
        device=device,
        max_samples=max_samples,
        gradient_accumulation_steps=gradient_accumulation_steps,
        early_stopping_patience=early_stopping_patience,
    )
    trainer = CachedDistillationTrainer(
        experiment,
        base_inference,
        teacher_root,
        student_root,
        model_path,
        output_dir,
        train_manifest,
        eval_manifest,
        options,
        modality_roots=modality_roots,
        unsafe_allow_overlap=unsafe_allow_overlap,
    )
    _dump(trainer.train())


@app.command("evaluate-local")
def evaluate_local_command(
    experiment_root: Path = typer.Option(..., exists=True, file_okay=False),
    output: Path | None = typer.Option(None),
    bootstrap_replicates: int = typer.Option(10000, min=0),
) -> None:
    _dump(evaluate_local(experiment_root, output, bootstrap_replicates=bootstrap_replicates)["aggregate"])


@app.command("compare-local")
def compare_local_command(
    reference_root: Path = typer.Option(..., exists=True, file_okay=False),
    candidate_root: Path = typer.Option(..., exists=True, file_okay=False),
    output: Path = typer.Option(...),
    bootstrap_replicates: int = typer.Option(10000, min=0),
) -> None:
    _dump(compare_local(reference_root, candidate_root, output, bootstrap_replicates)["metrics"])


@app.command("evaluate-official")
def evaluate_official_command(
    experiment_root: Path = typer.Option(..., exists=True, file_okay=False),
    omniinteract_repo: Path = typer.Option(..., exists=True, file_okay=False),
    dataset_root: Path = typer.Option(..., exists=True, file_okay=False),
    asr_model: Path = typer.Option(..., exists=True, file_okay=False),
    align_model: Path = typer.Option(..., exists=True, file_okay=False),
    gpu_ids: str = typer.Option("0"),
    num_workers: int = typer.Option(1, min=1),
    judge_api_url: str | None = typer.Option(None),
    judge_api_model: str | None = typer.Option(None),
    judge_api_key: str | None = typer.Option(None, envvar="JUDGE_API_KEY"),
    dry_run: bool = typer.Option(False),
) -> None:
    _dump(
        evaluate_official(
            experiment_root,
            omniinteract_repo,
            dataset_root,
            asr_model,
            align_model,
            gpu_ids,
            num_workers,
            judge_api_url,
            judge_api_model,
            judge_api_key,
            dry_run=dry_run,
        )
    )


@app.command("run-parallel")
def run_parallel(
    repo_root: Path = typer.Option(Path.cwd(), exists=True, file_okay=False),
    protocol: Path = typer.Option(..., exists=True, dir_okay=False),
    paths: Path = typer.Option(..., exists=True, dir_okay=False),
    fast_experiment: Path = typer.Option(..., exists=True, dir_okay=False),
    slow_experiment: Path = typer.Option(..., exists=True, dir_okay=False),
    parallel_id: str = typer.Option("c7_parallel"),
    output_root: Path = typer.Option(...),
    fast_gpu: str = typer.Option("0"),
    slow_gpu: str = typer.Option("1"),
    overwrite: bool = typer.Option(False),
    limit: int | None = typer.Option(None, min=1),
) -> None:
    _dump(
        run_parallel_processes(
            repo_root,
            protocol,
            paths,
            fast_experiment,
            slow_experiment,
            parallel_id,
            output_root,
            fast_gpu,
            slow_gpu,
            overwrite,
            limit,
        )["summary"]
    )


if __name__ == "__main__":
    app()
