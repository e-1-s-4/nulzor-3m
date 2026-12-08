"""Three-phase learning rate and training phase schedule (Stable -> Decay -> Distill)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class PhaseSchedule:
    total_steps: int
    warmup_steps: int
    phase1_end_step: int
    phase2_end_step: int
    phase3_end_step: int
    min_lr_frac: float = 0.1
    distill_min_frac: float = 0.02

    @classmethod
    def from_total_steps(
        cls,
        total_steps: int,
        warmup_max: int = 2000,
        min_lr_frac: float = 0.1,
        distill_min_frac: float = 0.02,
    ) -> "PhaseSchedule":
        # Exact prescribed proportions: 75.47% Stable / 22.64% Decay / 1.89% Distill
        p1 = max(1, round(total_steps * 0.7547))
        p2 = max(p1 + 1, round(total_steps * (0.7547 + 0.2264)))
        p3 = max(p2 + 1, total_steps)
        warmup = min(warmup_max, max(1, int(0.05 * total_steps)))
        return cls(
            total_steps=p3,
            warmup_steps=warmup,
            phase1_end_step=p1,
            phase2_end_step=p2,
            phase3_end_step=p3,
            min_lr_frac=min_lr_frac,
            distill_min_frac=distill_min_frac,
        )


def get_phase_and_lr(step: int, sched: PhaseSchedule) -> Tuple[str, float]:
    """
    Returns (phase_name, lr_multiplier in [distill_min_frac, 1.0]).
    step is 0-indexed optimizer step.
    """
    if step < sched.phase1_end_step:
        if step < sched.warmup_steps:
            mult = float(step + 1) / float(max(1, sched.warmup_steps))
        else:
            mult = 1.0
        return "phase1_stable", mult

    if step < sched.phase2_end_step:
        span = max(1, sched.phase2_end_step - sched.phase1_end_step)
        prog = min(1.0, max(0.0, float(step - sched.phase1_end_step) / float(span)))
        mult = 1.0 - prog * (1.0 - sched.min_lr_frac)
        return "phase2_decay", mult

    span = max(1, sched.phase3_end_step - sched.phase2_end_step)
    prog = min(1.0, max(0.0, float(step - sched.phase2_end_step) / float(span)))
    mult = sched.min_lr_frac - prog * (sched.min_lr_frac - sched.distill_min_frac)
    return "phase3_distill", mult
