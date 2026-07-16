from __future__ import annotations

from typing import Any


def squeeze_step(tensor: Any) -> Any:
    if tensor is None:
        return None
    while getattr(tensor, "ndim", 0) > 1 and tensor.shape[0] == 1:
        tensor = tensor.squeeze(0)
    return tensor


def sparse_conditional_kl(
    teacher_indices: Any,
    teacher_values: Any,
    student_indices: Any,
    student_values: Any,
    temperature: float = 1.0,
    missing_margin: float = 30.0,
) -> Any:
    """KL on the union of captured top-k support.

    This is deliberately named *conditional* KL: the capture format does not contain
    the full-vocabulary log-sum-exp. The metric is valid for paired diagnostics but must
    not be described as exact full-vocabulary KL in a paper.
    """
    import torch
    import torch.nn.functional as F

    ti = squeeze_step(teacher_indices).long()
    tv = squeeze_step(teacher_values).float()
    si = squeeze_step(student_indices).long()
    sv = squeeze_step(student_values).float()
    union = torch.unique(torch.cat([ti, si])).sort().values
    floor_t = tv.min() - missing_margin
    floor_s = sv.min() - missing_margin
    t_dense = torch.full((len(union),), floor_t, dtype=tv.dtype, device=tv.device)
    s_dense = torch.full((len(union),), floor_s, dtype=sv.dtype, device=sv.device)
    t_pos = torch.searchsorted(union, ti)
    s_pos = torch.searchsorted(union, si)
    t_dense[t_pos] = tv
    s_dense[s_pos] = sv.to(s_dense.device)
    t_log = F.log_softmax(t_dense / temperature, dim=-1)
    s_log = F.log_softmax(s_dense / temperature, dim=-1)
    return F.kl_div(s_log, t_log.exp(), reduction="sum") * (temperature**2)


def sparse_target_kl_from_hidden(
    corrected_hidden: Any,
    teacher_indices: Any,
    teacher_values: Any,
    lm_head_weight: Any,
    temperature: float = 2.0,
) -> tuple[Any, Any]:
    """Differentiable conditional KD using only teacher top-k rows of the LM head."""
    import torch.nn.functional as F

    hidden = squeeze_step(corrected_hidden).float()
    indices = squeeze_step(teacher_indices).long()
    targets = squeeze_step(teacher_values).float().to(hidden.device)
    rows = lm_head_weight.index_select(0, indices.cpu()).to(hidden.device, hidden.dtype)
    student_logits = rows @ hidden
    t_prob = F.softmax(targets / temperature, dim=-1)
    s_log = F.log_softmax(student_logits / temperature, dim=-1)
    kd = F.kl_div(s_log, t_prob, reduction="sum") * (temperature**2)
    hard = F.cross_entropy(student_logits.unsqueeze(0), t_prob.argmax().view(1))
    return kd, hard


def state_loss(student: Any, teacher: Any) -> Any:
    import torch.nn.functional as F

    return F.mse_loss(squeeze_step(student).float(), squeeze_step(teacher).float().to(student.device))


def innovation_loss(student: Any, teacher: Any) -> Any:
    import torch.nn.functional as F

    if student.shape[0] < 2:
        return student.new_zeros(())
    return F.mse_loss(student[1:] - student[:-1], teacher[1:] - teacher[:-1])


def partition_composition_loss(student: Any, teacher_fine: Any, ratio: int) -> Any:
    """Match a coarse student transition to the sum of causal fine teacher updates."""
    import torch
    import torch.nn.functional as F

    if ratio < 2 or student.shape[0] < 2:
        return student.new_zeros(())
    losses = []
    for i in range(1, student.shape[0]):
        end = i * ratio
        start = (i - 1) * ratio
        if end >= teacher_fine.shape[0]:
            break
        local_updates = teacher_fine[start + 1 : end + 1] - teacher_fine[start:end]
        teacher_composed = local_updates.sum(dim=0)
        student_update = student[i] - student[i - 1]
        losses.append(F.mse_loss(student_update, teacher_composed))
    return torch.stack(losses).mean() if losses else student.new_zeros(())


def joint_increment(h_av: Any, h_a: Any, h_v: Any) -> Any:
    return h_av - 0.5 * (h_a + h_v)


def cross_av_loss(s_av: Any, s_a: Any, s_v: Any, t_av: Any, t_a: Any, t_v: Any) -> Any:
    import torch.nn.functional as F

    return F.mse_loss(joint_increment(s_av, s_a, s_v), joint_increment(t_av, t_a, t_v))


def entropy_confidence(values: Any, beta_min: float = 0.05, beta_max: float = 0.95) -> Any:
    import math


    values = squeeze_step(values).float()
    probs = values.softmax(dim=-1)
    entropy = -(probs * probs.clamp_min(1e-9).log()).sum()
    confidence = (1.0 - entropy / max(math.log(max(2, values.numel())), 1e-9)).clamp(0.0, 1.0)
    return beta_min + (beta_max - beta_min) * confidence


def fixed_random_projection(hidden_dim: int, out_dim: int, seed: int, device: Any) -> Any:
    import torch

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    matrix = torch.randn(hidden_dim, out_dim, generator=generator, dtype=torch.float32)
    matrix = torch.linalg.qr(matrix, mode="reduced").Q
    if matrix.shape[1] < out_dim:
        extra = torch.randn(hidden_dim, out_dim - matrix.shape[1], generator=generator)
        matrix = torch.cat([matrix, extra], dim=1)
    return matrix[:, :out_dim].to(device)


def causal_plan_targets(teacher: Any, projection: Any) -> Any:
    """Four causal summaries used as a validation target for fixed latent slots."""
    import torch

    outputs = []
    running_sum = torch.zeros_like(teacher[0])
    innovations = []
    return_state = teacher[0]
    max_change = teacher.new_tensor(-1.0)
    for i, current in enumerate(teacher):
        running_sum = running_sum + current
        goal = running_sum / float(i + 1)
        innovation = current - teacher[i - 1] if i else torch.zeros_like(current)
        innovations.append(innovation)
        change = innovation.pow(2).mean()
        if bool(change > max_change):
            max_change = change.detach()
            return_state = current
        recent = torch.stack(innovations[max(0, len(innovations) - 4) :]).mean(dim=0)
        stacked = torch.stack([goal, current, recent, return_state], dim=0)
        outputs.append(stacked @ projection)
    return torch.stack(outputs, dim=0)


def continuation_conservation(before: Any, after: Any, unfinished_mask: Any) -> Any:
    mask = unfinished_mask.to(before.device, before.dtype).unsqueeze(-1)
    denominator = mask.sum().clamp_min(1.0)
    return ((before - after).pow(2) * mask).sum() / denominator
