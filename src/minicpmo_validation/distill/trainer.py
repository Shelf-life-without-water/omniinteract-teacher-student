from __future__ import annotations

import json
import math
import random
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from safetensors.torch import save_file

from ..components.c5_plan import PlanSlotModule
from ..components.residual_adapter import ResidualAdapter
from ..config import read_yaml
from ..manifest import load_manifest
from .cache import ExperimentCache, align_steps, common_sample_ids, load_experiment_cache
from .losses import (
    causal_plan_targets,
    continuation_conservation,
    cross_av_loss,
    entropy_confidence,
    fixed_random_projection,
    sparse_target_kl_from_hidden,
)
from .model_weights import load_lm_head_weight
from .overlap import assert_disjoint_manifests


@dataclass
class TrainerOptions:
    epochs: int = 5
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    bottleneck_dim: int = 256
    dropout: float = 0.0
    temperature: float = 2.0
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "cuda:0"
    max_samples: int | None = None
    log_every: int = 10
    gradient_accumulation_steps: int = 32
    early_stopping_patience: int = 2


class CachedDistillationTrainer:
    """Train a lightweight decision-boundary adapter from frozen streaming traces.

    This trainer is intentionally a *validation trainer*: it proves whether a proposed
    signal is learnable without rewriting the full upstream full-duplex training stack.
    It never mutates the teacher or MiniCPM-o checkpoint. Full-paper training should
    port the validated objective into the original upstream trainer after the signal is
    shown to be useful.
    """

    def __init__(
        self,
        experiment_config: str | Path,
        base_inference_config: str | Path,
        teacher_root: str | Path,
        student_root: str | Path,
        model_path: str | Path,
        output_dir: str | Path,
        train_manifest: str | Path,
        eval_manifest: str | Path,
        options: TrainerOptions | None = None,
        modality_roots: dict[str, str | Path] | None = None,
        unsafe_allow_overlap: bool = False,
    ) -> None:
        self.experiment_path = Path(experiment_config)
        self.base_inference_path = Path(base_inference_config)
        self.experiment = read_yaml(self.experiment_path)
        self.base_inference = read_yaml(self.base_inference_path)
        self.teacher = load_experiment_cache(teacher_root)
        self.student = load_experiment_cache(student_root)
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.options = options or TrainerOptions()
        self.train_manifest_path = Path(train_manifest).expanduser().resolve()
        self.eval_manifest_path = Path(eval_manifest).expanduser().resolve()
        self.overlap_report = assert_disjoint_manifests(
            self.train_manifest_path, self.eval_manifest_path, unsafe_allow_overlap=unsafe_allow_overlap
        )
        self.train_manifest_ids = [row.sample_id for row in load_manifest(self.train_manifest_path)]
        self.eval_manifest_ids = [row.sample_id for row in load_manifest(self.eval_manifest_path)]
        self.modality_roots = modality_roots or {}
        self.modality_caches: dict[str, ExperimentCache] = {
            key: load_experiment_cache(value) for key, value in self.modality_roots.items()
        }
        self.objectives = {k: float(v) for k, v in self.experiment.get("objectives", {}).items()}
        c2_cfg = self.experiment.get("components", {}).get("c2_balanced_av", {})
        self.use_uncertainty = bool(c2_cfg.get("uncertainty", False))
        self.beta_min = float(c2_cfg.get("beta_min", 0.05))
        self.beta_max = float(c2_cfg.get("beta_max", 0.95))
        self.component_kind = self._component_kind()
        self.log_rows: list[dict[str, Any]] = []

    def _component_kind(self) -> str:
        components = self.experiment.get("components", {})
        if components.get("c5_plan", {}).get("enabled"):
            return "plan"
        if components.get("c6_continuation", {}).get("enabled"):
            return "continuation"
        return "residual"

    @staticmethod
    def _vector(tensor: Any, device: str) -> Any:
        tensor = tensor.float()
        while tensor.ndim > 1 and tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        return tensor.to(device)

    def _split_ids(self) -> tuple[list[str], list[str]]:
        common = set(common_sample_ids(self.teacher, self.student))
        if self.modality_caches:
            common &= set(common_sample_ids(self.teacher, self.student, *self.modality_caches.values()))
        train_ids = [sample_id for sample_id in self.train_manifest_ids if sample_id in common]
        val_ids = [sample_id for sample_id in self.eval_manifest_ids if sample_id in common]
        missing_train = sorted(set(self.train_manifest_ids) - common)
        missing_val = sorted(set(self.eval_manifest_ids) - common)
        if missing_train:
            raise ValueError(
                f"Training caches are missing {len(missing_train)} train samples; first={missing_train[:5]}"
            )
        if missing_val:
            raise ValueError(
                f"Training caches are missing {len(missing_val)} dev samples; first={missing_val[:5]}"
            )
        if self.options.max_samples is not None:
            ranked = sorted(
                train_ids,
                key=lambda sample_id: __import__("hashlib").sha256(
                    f"{self.options.seed}\0train\0{sample_id}".encode()
                ).hexdigest(),
            )
            train_ids = ranked[: self.options.max_samples]
        if not train_ids or not val_ids:
            raise ValueError(
                f"Explicit external train/dev split is empty: train={len(train_ids)}, dev={len(val_ids)}"
            )
        return train_ids, val_ids

    def _build_module(self, hidden_dim: int) -> Any:
        if self.component_kind in {"plan", "continuation"}:
            return PlanSlotModule(
                hidden_dim=hidden_dim,
                num_slots=4,
                bottleneck_dim=self.options.bottleneck_dim,
                dropout=self.options.dropout,
            )
        return ResidualAdapter(
            hidden_dim=hidden_dim,
            bottleneck_dim=self.options.bottleneck_dim,
            dropout=self.options.dropout,
        )

    def _trajectory(self, sample_id: str) -> list[tuple[Any, Any]]:
        return align_steps(self.teacher.samples[sample_id], self.student.samples[sample_id])

    def _modality_steps(self, sample_id: str, prefix_ms: int) -> dict[str, Any] | None:
        if not self.modality_caches:
            return None
        result = {}
        for key, cache in self.modality_caches.items():
            matches = {step.prefix_ms: step for step in cache.samples[sample_id].steps}
            if prefix_ms not in matches:
                return None
            result[key] = matches[prefix_ms]
        return result

    def _loss_for_sample(self, module: Any, sample_id: str, lm_head: Any, train: bool) -> tuple[Any, dict[str, float]]:
        import torch
        import torch.nn.functional as F

        pairs = self._trajectory(sample_id)
        if not pairs:
            raise ValueError(f"No aligned prefixes for {sample_id}")
        if hasattr(module, "reset_state"):
            module.reset_state(batch_size=1, device=self.options.device, dtype=torch.float32)

        teacher_states = []
        corrected_states = []
        slot_states = []
        kd_terms, hard_terms, hidden_terms, cross_terms = [], [], [], []
        prototype_terms, partition_terms = [], []
        beta_terms = []
        for teacher_step, student_step in pairs:
            t = self._vector(teacher_step.hidden, self.options.device)
            s = self._vector(student_step.hidden, self.options.device)
            if self.component_kind in {"plan", "continuation"}:
                corrected, slots = module(s.unsqueeze(0), update=True, detach_state=not train)
                corrected = corrected.squeeze(0)
                slot_states.append(slots.squeeze(0))
            else:
                corrected = module(s.unsqueeze(0)).squeeze(0)
            teacher_states.append(t)
            corrected_states.append(corrected)

            if teacher_step.logits_indices is not None and teacher_step.logits_values is not None:
                kd, hard = sparse_target_kl_from_hidden(
                    corrected,
                    teacher_step.logits_indices,
                    teacher_step.logits_values,
                    lm_head,
                    temperature=self.options.temperature,
                )
                if self.use_uncertainty:
                    beta = entropy_confidence(
                        teacher_step.logits_values,
                        beta_min=self.beta_min,
                        beta_max=self.beta_max,
                    ).to(corrected.device)
                    kd_terms.append(kd * beta)
                    hard_terms.append(hard * (1.0 - beta))
                    beta_terms.append(beta)
                else:
                    kd_terms.append(kd)
                    hard_terms.append(hard)
            hidden_terms.append(F.mse_loss(corrected, t))

            if (
                self.objectives.get("cross_av", 0.0) > 0
                or self.objectives.get("prototype", 0.0) > 0
            ) and self.modality_caches:
                modes = self._modality_steps(sample_id, student_step.prefix_ms)
                if modes:
                    required = ["teacher_a", "teacher_v", "student_a", "student_v"]
                    if all(key in modes for key in required):
                        ta = self._vector(modes["teacher_a"].hidden, self.options.device)
                        tv = self._vector(modes["teacher_v"].hidden, self.options.device)
                        sa = module(self._vector(modes["student_a"].hidden, self.options.device).unsqueeze(0)).squeeze(0)
                        sv = module(self._vector(modes["student_v"].hidden, self.options.device).unsqueeze(0)).squeeze(0)
                        cross_terms.append(cross_av_loss(corrected, sa, sv, t, ta, tv))
                        prototype_terms.append(
                            (
                                F.mse_loss(F.normalize(corrected, dim=-1), F.normalize(t, dim=-1))
                                + F.mse_loss(F.normalize(sa, dim=-1), F.normalize(ta, dim=-1))
                                + F.mse_loss(F.normalize(sv, dim=-1), F.normalize(tv, dim=-1))
                            )
                            / 3.0
                        )

            if self.objectives.get("partition", 0.0) > 0 and "student_partition_fine" in self.modality_caches:
                modes = self._modality_steps(sample_id, student_step.prefix_ms)
                if modes and "student_partition_fine" in modes:
                    fine_hidden = self._vector(
                        modes["student_partition_fine"].hidden, self.options.device
                    )
                    fine_corrected = module(fine_hidden.unsqueeze(0)).squeeze(0)
                    partition_terms.append(F.mse_loss(corrected, fine_corrected))

        teacher_tensor = torch.stack(teacher_states)
        corrected_tensor = torch.stack(corrected_states)
        zero = corrected_tensor.new_zeros(())
        terms: dict[str, Any] = {
            "logit_kd": torch.stack(kd_terms).mean() if kd_terms else zero,
            # In cached validation, CE uses the teacher top-1 as an explicit hard target.
            # This is recorded in metadata and is not mislabeled as ground-truth CE.
            "ce": torch.stack(hard_terms).mean() if hard_terms else zero,
            "hidden_kd": torch.stack(hidden_terms).mean() if hidden_terms else zero,
            "state": torch.stack(hidden_terms).mean() if hidden_terms else zero,
            "cross_av": torch.stack(cross_terms).mean() if cross_terms else zero,
            "prototype": torch.stack(prototype_terms).mean() if prototype_terms else zero,
        }
        if corrected_tensor.shape[0] > 1:
            terms["innovation"] = F.mse_loss(
                corrected_tensor[1:] - corrected_tensor[:-1],
                teacher_tensor[1:] - teacher_tensor[:-1],
            )
            terms["partition"] = (
                torch.stack(partition_terms).mean() if partition_terms else zero
            )
        else:
            terms["innovation"] = zero
            terms["partition"] = zero

        if self.component_kind == "plan":
            projection = fixed_random_projection(
                teacher_tensor.shape[-1], self.options.bottleneck_dim, self.options.seed, teacher_tensor.device
            )
            targets = causal_plan_targets(teacher_tensor, projection).detach()
            slots = torch.stack(slot_states)
            terms["plan"] = F.mse_loss(slots, targets)

        if self.component_kind == "continuation":
            slots = torch.stack(slot_states)
            losses = []
            masks = self.student.samples[sample_id].metadata.get("continuation_masks", [])
            times = [pair[1].prefix_end_s for pair in pairs]
            for item in masks:
                onset = float(item["interrupt_s"])
                unfinished = torch.as_tensor(
                    item["unfinished_mask"], device=slots.device, dtype=slots.dtype
                )
                if unfinished.numel() != 4:
                    raise ValueError(f"C6 unfinished mask must have four entries: {sample_id}")
                before = [i for i, value in enumerate(times) if value <= onset]
                after = [i for i, value in enumerate(times) if value >= onset + 2.0]
                if before and after:
                    losses.append(
                        continuation_conservation(slots[before[-1]], slots[after[0]], unfinished)
                    )
            required = bool(
                self.experiment.get("components", {})
                .get("c6_continuation", {})
                .get("unfinished_mask_required", False)
            )
            if required and self.objectives.get("continuation", 0.0) > 0 and not losses:
                raise ValueError(
                    f"C6 requires explicit continuation_masks but none were usable for {sample_id}. "
                    "Add length-4 unfinished_mask fields to the disjoint training annotations."
                )
            terms["continuation"] = torch.stack(losses).mean() if losses else zero

        total = zero
        # Every optimized signal is explicit in the experiment YAML. We deliberately
        # avoid an implicit hidden-state anchor because it would contaminate the B1a
        # logit-only ablation and weaken component-level attribution.
        for key, weight in self.objectives.items():
            if key in terms and weight:
                total = total + float(weight) * terms[key]
        if not total.requires_grad:
            raise RuntimeError("Configured objectives produce no differentiable training loss")
        metrics = {key: float(value.detach().cpu()) for key, value in terms.items()}
        metrics["total"] = float(total.detach().cpu())
        metrics["mean_beta"] = (
            float(torch.stack(beta_terms).mean().detach().cpu()) if beta_terms else math.nan
        )
        return total, metrics

    def _run_ids(self, module: Any, ids: list[str], lm_head: Any, train: bool, optimizer: Any | None) -> dict[str, float]:
        import torch

        totals: dict[str, list[float]] = {}
        order = list(ids)
        if train:
            random.Random(self.options.seed + len(self.log_rows)).shuffle(order)
        module.train(train)
        accumulation = max(1, int(self.options.gradient_accumulation_steps))
        if train:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)
        pending = 0
        for index, sample_id in enumerate(order, 1):
            with torch.set_grad_enabled(train):
                loss, metrics = self._loss_for_sample(module, sample_id, lm_head, train=train)
                if train:
                    (loss / accumulation).backward()
                    pending += 1
                    if pending == accumulation or index == len(order):
                        torch.nn.utils.clip_grad_norm_(module.parameters(), self.options.grad_clip)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        pending = 0
            for key, value in metrics.items():
                if not math.isnan(value):
                    totals.setdefault(key, []).append(value)
            if train and index % self.options.log_every == 0:
                print(
                    f"train {index}/{len(order)} total={metrics['total']:.6f} "
                    f"sample={sample_id} accum={accumulation}"
                )
        return {key: sum(values) / len(values) for key, values in totals.items() if values}

    def train(self) -> dict[str, Any]:
        import torch

        torch.manual_seed(self.options.seed)
        random.seed(self.options.seed)
        train_ids, val_ids = self._split_ids()
        first_pair = self._trajectory(train_ids[0])[0]
        hidden_dim = int(self._vector(first_pair[1].hidden, "cpu").numel())
        module = self._build_module(hidden_dim).to(self.options.device, torch.float32)
        lm_head, lm_head_meta = load_lm_head_weight(self.model_path)
        if lm_head.shape[1] != hidden_dim:
            raise ValueError(
                f"LM-head hidden dim {lm_head.shape[1]} differs from captured hidden dim {hidden_dim}. "
                "Check the resolved capture hook before training."
            )
        optimizer = torch.optim.AdamW(
            module.parameters(),
            lr=self.options.learning_rate,
            weight_decay=self.options.weight_decay,
        )
        best_state = None
        best_val = math.inf
        epochs_without_improvement = 0
        started = time.time()
        for epoch in range(1, self.options.epochs + 1):
            train_metrics = self._run_ids(module, train_ids, lm_head, True, optimizer)
            val_metrics = self._run_ids(module, val_ids, lm_head, False, None)
            row = {"epoch": epoch, "train": train_metrics, "validation": val_metrics}
            self.log_rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
            score = val_metrics.get("total", math.inf)
            if score < best_val:
                best_val = score
                epochs_without_improvement = 0
                best_state = {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= max(1, self.options.early_stopping_patience):
                    print(
                        f"Early stopping after epoch {epoch}: "
                        f"no improvement for {epochs_without_improvement} epoch(s)."
                    )
                    break
        if best_state is None:
            best_state = {key: value.detach().cpu() for key, value in module.state_dict().items()}
        module.load_state_dict(best_state)

        artifact = self.output_dir / f"{self.experiment['experiment_id']}.safetensors"
        save_file({key: value.detach().cpu().contiguous() for key, value in module.state_dict().items()}, str(artifact))
        architecture = {
            "hidden_dim": hidden_dim,
            "bottleneck_dim": self.options.bottleneck_dim,
            "dropout": self.options.dropout,
        }
        if self.component_kind in {"plan", "continuation"}:
            architecture["num_slots"] = 4
        metadata = {
            "artifact_type": self.component_kind,
            "architecture": architecture,
            "experiment": self.experiment,
            "base_inference_config": str(self.base_inference_path),
            "teacher_experiment": self.teacher.experiment_id,
            "student_experiment": self.student.experiment_id,
            "teacher_config_hash": self.teacher.config_hash,
            "student_config_hash": self.student.config_hash,
            "teacher_manifest_sha256": self.teacher.manifest_sha256,
            "student_manifest_sha256": self.student.manifest_sha256,
            "train_eval_overlap": self.overlap_report,
            "train_manifest": str(self.train_manifest_path),
            "eval_manifest": str(self.eval_manifest_path),
            "train_manifest_sha256": __import__("hashlib").sha256(self.train_manifest_path.read_bytes()).hexdigest(),
            "eval_manifest_sha256": __import__("hashlib").sha256(self.eval_manifest_path.read_bytes()).hexdigest(),
            "train_rows": len(train_ids),
            "eval_rows": len(val_ids),
            "lm_head": lm_head_meta,
            "options": self.options.__dict__,
            "best_validation_total": best_val,
            "elapsed_s": time.time() - started,
            "hard_ce_source": "teacher_top1_from_captured_logits",
            "scope_note": "cached decision-boundary validation adapter; not full-checkpoint training",
            "training_log": self.log_rows,
        }
        artifact.with_suffix(".json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (self.output_dir / "training_log.json").write_text(
            json.dumps(self.log_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        inference_yaml = self._write_inference_config(artifact)
        return {
            "artifact": str(artifact),
            "metadata": str(artifact.with_suffix('.json')),
            "inference_config": str(inference_yaml),
            "best_validation_total": best_val,
        }

    def _write_inference_config(self, artifact: Path) -> Path:
        result = deepcopy(self.base_inference)
        result["experiment_id"] = f"{self.experiment['experiment_id']}_trained"
        result["description"] = f"Trained cached validation adapter for {self.experiment['experiment_id']}"
        result["group"] = self.experiment.get("group", "C")
        result["mode"] = "inference"
        result["parent"] = self.experiment.get("parent")
        components = deepcopy(result.get("components", {}))
        if self.component_kind == "residual":
            components["residual_adapter"] = {"enabled": True, "artifact": str(artifact)}
        elif self.component_kind == "plan":
            components["c5_plan"] = {"enabled": True, "artifact": str(artifact), "num_slots": 4}
        else:
            components["c6_continuation"] = {
                "enabled": True,
                "artifact": str(artifact),
                "num_slots": 4,
            }
        result["components"] = components
        path = self.output_dir / f"{result['experiment_id']}.yaml"
        path.write_text(yaml.safe_dump(result, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return path
