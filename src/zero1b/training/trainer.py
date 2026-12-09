from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from zero1b.config import ModelConfig
from zero1b.data import load_token_data, sample_batch
from zero1b.model import ZERO1B, count_parameters
from zero1b.training.checkpoint import load_checkpoint, save_checkpoint
from zero1b.training.schedule import cosine_with_warmup


def _evaluate(model, data, *, device, batch_size, context_length, batches):
    was_training = model.training
    model.eval()
    losses = []
    try:
        with torch.no_grad():
            for _ in range(batches):
                x, y = sample_batch(data, batch_size, context_length, device)
                _, loss = model(x, y)
                if loss is None:
                    raise RuntimeError("model returned no validation loss")
                losses.append(float(loss.item()))
    finally:
        model.train(was_training)
    return sum(losses) / len(losses)


def train(
    config: ModelConfig,
    *,
    data_dir: str,
    out_dir: str,
    steps: int,
    batch_size: int = 4,
    learning_rate: float = 3e-4,
    min_lr: float = 3e-5,
    warmup_steps: int = 10,
    grad_accum_steps: int = 1,
    eval_interval: int = 50,
    eval_batches: int = 10,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    device_name: str = "cpu",
    seed: int = 1337,
    resume: str | None = None,
):
    if steps <= 0 or batch_size <= 0 or grad_accum_steps <= 0:
        raise ValueError("steps, batch_size and grad_accum_steps must be positive")
    if eval_interval <= 0 or eval_batches <= 0:
        raise ValueError("eval_interval and eval_batches must be positive")
    if not 0 <= warmup_steps < steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < steps")
    if learning_rate <= 0 or not 0 <= min_lr <= learning_rate:
        raise ValueError("learning rates must satisfy learning_rate > 0 and 0 <= min_lr <= lr")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")

    data_path = Path(data_dir)
    train_data = load_token_data(data_path / "train.bin")
    val_data = load_token_data(data_path / "val.bin")
    if int(train_data.max()) >= config.vocab_size or int(val_data.max()) >= config.vocab_size:
        raise ValueError("Token IDs in the dataset must be smaller than config.vocab_size")

    model = ZERO1B(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.95)
    )
    start_step = 0
    best_val = math.inf
    if resume:
        checkpoint = load_checkpoint(resume, map_location=device)
        if checkpoint.get("config") != config.to_dict():
            raise ValueError("checkpoint model config does not match requested config")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"]) + 1
        best_val = float(checkpoint.get("best_val", math.inf))
        if "python_rng" in checkpoint:
            random.setstate(checkpoint["python_rng"])
            np.random.set_state(checkpoint["numpy_rng"])
            torch.set_rng_state(checkpoint["torch_rng"].cpu())
            if device.type == "cuda" and checkpoint.get("cuda_rng"):
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "metrics.jsonl"
    started = time.time()
    model.train()

    for step in range(start_step, steps):
        lr = cosine_with_warmup(
            step, peak_lr=learning_rate, min_lr=min_lr,
            warmup_steps=warmup_steps, total_steps=steps,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for _ in range(grad_accum_steps):
            x, y = sample_batch(train_data, batch_size, config.context_length, device)
            _, loss = model(x, y)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss at step {step}")
            (loss / grad_accum_steps).backward()
            accumulated_loss += float(loss.detach().item()) / grad_accum_steps
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        record = {
            "step": step,
            "train_loss": accumulated_loss,
            "learning_rate": lr,
            "elapsed_seconds": round(time.time() - started, 3),
        }
        if step % eval_interval == 0 or step == steps - 1:
            val_loss = _evaluate(
                model, val_data, device=device, batch_size=batch_size,
                context_length=config.context_length, batches=eval_batches,
            )
            record["val_loss"] = val_loss
            record["parameters"] = count_parameters(model)
            payload = {
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_val": min(best_val, val_loss),
                "config": config.to_dict(),
                "seed": seed,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            }
            save_checkpoint(output / "latest.pt", payload)
            if val_loss < best_val:
                best_val = val_loss
                payload["best_val"] = best_val
                save_checkpoint(output / "best.pt", payload)

        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)

    return output / "latest.pt"
