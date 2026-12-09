from __future__ import annotations

import math


def cosine_with_warmup(
    step: int, *, peak_lr: float, min_lr: float,
    warmup_steps: int, total_steps: int,
) -> float:
    if total_steps <= 0 or not 0 <= warmup_steps < total_steps:
        raise ValueError("require total_steps > warmup_steps >= 0")
    if not 0 <= min_lr <= peak_lr or step < 0:
        raise ValueError("invalid learning rates or step")
    if warmup_steps and step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
