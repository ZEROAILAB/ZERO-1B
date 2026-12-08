from __future__ import annotations

import math

import torch


def bits_per_byte(total_nll_nats: float, byte_count: int) -> float:
    """Convert summed next-token NLL in nats to bits per UTF-8 byte."""
    if byte_count <= 0:
        raise ValueError("byte_count must be positive")
    return total_nll_nats / (math.log(2.0) * byte_count)


@torch.no_grad()
def mean_token_loss(model, batches, device: torch.device) -> float:
    if not batches:
        raise ValueError("batches cannot be empty")
    was_training = model.training
    model.eval()
    values = []
    try:
        for inputs, targets in batches:
            _, loss = model(inputs.to(device), targets.to(device))
            if loss is None:
                raise RuntimeError("model returned no loss")
            values.append(float(loss.item()))
    finally:
        model.train(was_training)
    return sum(values) / len(values)
