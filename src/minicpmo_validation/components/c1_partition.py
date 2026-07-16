from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AlignedState:
    prefix_end_s: float
    teacher: Any
    student: Any


def align_by_prefix(
    teacher: list[tuple[float, Any]],
    student: list[tuple[float, Any]],
    tolerance_ms: float = 1.0,
) -> list[AlignedState]:
    tolerance = tolerance_ms / 1000.0
    t_map = sorted(teacher, key=lambda x: x[0])
    s_map = sorted(student, key=lambda x: x[0])
    aligned: list[AlignedState] = []
    i = 0
    for s_time, s_state in s_map:
        while i + 1 < len(t_map) and t_map[i + 1][0] <= s_time + tolerance:
            i += 1
        if i < len(t_map) and abs(t_map[i][0] - s_time) <= tolerance:
            aligned.append(AlignedState(s_time, t_map[i][1], s_state))
    return aligned


def partition_losses(
    teacher_states: list[Any],
    student_states: list[Any],
    delta_steps: int = 1,
) -> dict[str, Any]:
    import torch

    if len(teacher_states) != len(student_states):
        raise ValueError("Teacher/student aligned state lengths differ")
    if not teacher_states:
        raise ValueError("No aligned states")
    t = torch.stack([x.float() for x in teacher_states])
    s = torch.stack([x.float() for x in student_states])
    state = torch.nn.functional.mse_loss(s, t)
    if len(t) <= delta_steps:
        innovation = torch.zeros((), device=t.device)
    else:
        t_delta = t[delta_steps:] - t[:-delta_steps]
        s_delta = s[delta_steps:] - s[:-delta_steps]
        innovation = torch.nn.functional.mse_loss(s_delta, t_delta)
    return {"state": state, "innovation": innovation}
