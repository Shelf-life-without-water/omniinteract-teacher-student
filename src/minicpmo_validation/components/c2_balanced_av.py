from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def joint_increment(h_av: Any, h_a: Any, h_v: Any) -> Any:
    return h_av - 0.5 * (h_a + h_v)


def cross_interaction_loss(
    student_av: Any,
    student_a: Any,
    student_v: Any,
    teacher_av: Any,
    teacher_a: Any,
    teacher_v: Any,
) -> Any:
    import torch.nn.functional as F

    return F.mse_loss(
        joint_increment(student_av, student_a, student_v),
        joint_increment(teacher_av, teacher_a, teacher_v),
    )


def uncertainty_beta(
    teacher_logits: Any,
    beta_min: float = 0.05,
    beta_max: float = 0.95,
) -> Any:
    """Entropy-derived sample weight; high-confidence teachers receive larger KD weight."""
    import torch

    probs = teacher_logits.float().softmax(dim=-1)
    entropy = -(probs * probs.clamp_min(1e-9).log()).sum(dim=-1)
    max_entropy = torch.log(torch.tensor(probs.shape[-1], device=probs.device, dtype=probs.dtype))
    confidence = (1.0 - entropy / max_entropy.clamp_min(1e-9)).clamp(0.0, 1.0)
    return beta_min + (beta_max - beta_min) * confidence


@dataclass
class PrototypeBank:
    momentum: float = 0.95
    audio: Any | None = None
    visual: Any | None = None
    joint: Any | None = None

    def update(self, audio: Any, visual: Any, joint: Any) -> None:
        def ema(old: Any | None, new: Any) -> Any:
            value = new.detach().mean(dim=0)
            return value if old is None else self.momentum * old + (1 - self.momentum) * value

        self.audio = ema(self.audio, audio)
        self.visual = ema(self.visual, visual)
        self.joint = ema(self.joint, joint)
