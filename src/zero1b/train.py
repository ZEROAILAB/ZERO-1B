"""Train the decoder from a TOML config and uint16 token streams."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import tomllib
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from .config import ModelConfig
from .model import ZEROTransformer


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_tokens(path: Path) -> np.memmap:
    if not path.is_file():
        raise FileNotFoundError(f"Missing token file: {path}. Run zero1b-prepare first.")
    if path.stat().st_size % np.dtype("<u2").itemsize:
        raise ValueError(f"{path} size is not aligned to uint16 token IDs")
    tokens = np.memmap(path, dtype="<u2", mode="r")
    if tokens.size == 0:
        raise ValueError(f"Token file is empty: {path}")
    return tokens


def _batch(tokens: np.memmap, batch_size: int, block_size: int, rng: np.random.Generator,
           device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if len(tokens) <= block_size:
        raise ValueError(f"token stream needs more than {block_size} tokens; found {len(tokens)}")
    starts = rng.integers(0, len(tokens) - block_size, size=batch_size)
    x = np.stack([np.asarray(tokens[s : s + block_size], dtype=np.int64) for s in starts])
    y = np.stack([np.asarray(tokens[s + 1 : s + block_size + 1], dtype=np.int64) for s in starts])
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def _learning_rate(step: int, cfg: dict[str, object]) -> float:
    peak = float(cfg["learning_rate"])
    floor = float(cfg["min_learning_rate"])
    warmup = int(cfg["warmup_iters"])
    maximum = int(cfg["max_iters"])
    if warmup and step < warmup:
        return peak * step / warmup
    progress = min(1.0, max(0.0, (step - warmup) / max(1, maximum - warmup)))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


@torch.inference_mode()
def _estimate_loss(model: ZEROTransformer, streams: dict[str, np.memmap], cfg: dict[str, object],
                   rng: np.random.Generator, device: torch.device, autocast):
    model.eval()
    result = {}
    for split, tokens in streams.items():
        losses = []
        for _ in range(int(cfg["eval_iters"])):
            x, y = _batch(tokens, int(cfg["batch_size"]), model.config.block_size, rng, device)
            with autocast():
                _, loss = model(x, y)
            losses.append(float(loss.item()))
        result[split] = sum(losses) / len(losses)
    model.train()
    return result


def _save_checkpoint(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train(config_path: Path, device_name: str = "auto", resume: Path | None = None) -> None:
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    model_cfg = ModelConfig.from_dict(config["model"])
    train_cfg: dict[str, object] = config["training"]
    seed = int(train_cfg["seed"])
    random.seed(seed)
    np_rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = choose_device(device_name)
    model = ZEROTransformer(model_cfg).to(device)
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.dim() >= 2 else no_decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": float(train_cfg["weight_decay"])},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(train_cfg["learning_rate"]),
        betas=(0.9, 0.95),
    )

    start_iter = 0
    best_validation = float("inf")
    if resume:
        checkpoint = torch.load(resume, map_location=device, weights_only=False)
        if checkpoint["model_config"] != model_cfg.to_dict():
            raise ValueError("checkpoint model config does not match the selected config")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_iter = int(checkpoint["iteration"])
        best_validation = float(checkpoint.get("best_validation_loss", float("inf")))
        if "numpy_rng_state" in checkpoint:
            np_rng.bit_generator.state = checkpoint["numpy_rng_state"]
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])

    data_dir = Path(str(train_cfg["data_dir"]))
    streams = {name: _load_tokens(data_dir / f"{name}.bin") for name in ("train", "validation")}
    for name, tokens in streams.items():
        if int(tokens.max()) >= model_cfg.vocab_size:
            raise ValueError(f"{name} token ID exceeds configured vocabulary")

    precision = str(train_cfg["precision"])
    if precision not in {"fp32", "bf16", "fp16"}:
        raise ValueError("precision must be fp32, bf16, or fp16")
    use_amp = device.type == "cuda" and precision in {"bf16", "fp16"}
    if precision != "fp32" and device.type != "cuda":
        print(
            f"{device} training uses FP32; requested {precision} autocast is enabled only on CUDA."
        )
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    if use_amp and precision == "bf16" and not torch.cuda.is_bf16_supported():
        amp_dtype = torch.float16
        print("CUDA device lacks BF16 support; using FP16 autocast with gradient scaling.")
    def autocast_context():
        if use_amp:
            return torch.autocast(device_type="cuda", dtype=amp_dtype)
        return nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    output_dir = Path(str(train_cfg["out_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "metrics.jsonl"
    manifest_path = data_dir / "manifest.json"
    data_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    )
    if data_manifest and int(data_manifest.get("vocab_size", -1)) != model_cfg.vocab_size:
        raise ValueError("data manifest vocabulary does not match the model config")
    batch_size = int(train_cfg["batch_size"])
    accumulation = int(train_cfg["gradient_accumulation_steps"])
    max_iters = int(train_cfg["max_iters"])

    print(f"Device: {device} | parameters: {model_cfg.parameter_count():,}")
    print(f"Model config: {json.dumps(model_cfg.to_dict(), sort_keys=True)}")
    print(f"Effective batch: {batch_size * accumulation} sequences per optimizer step")
    model.train()
    for iteration in range(start_iter + 1, max_iters + 1):
        learning_rate = _learning_rate(iteration, train_cfg)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for _ in range(accumulation):
            x, y = _batch(streams["train"], batch_size, model_cfg.block_size, np_rng, device)
            with autocast_context():
                _, loss = model(x, y)
                scaled_loss = loss / accumulation
            scaler.scale(scaled_loss).backward()
            accumulated_loss += float(loss.detach().item()) / accumulation
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
        scaler.step(optimizer)
        scaler.update()

        record: dict[str, int | float | str] = {
            "iteration": iteration,
            "train_loss": accumulated_loss,
            "learning_rate": learning_rate,
            "seconds": time.perf_counter() - started,
        }
        if iteration % int(train_cfg["eval_interval"]) == 0 or iteration == max_iters:
            losses = _estimate_loss(model, streams, train_cfg, np_rng, device, autocast_context)
            record.update({f"{key}_loss": value for key, value in losses.items()})
            print(
                f"iter {iteration:>7} | train {accumulated_loss:.4f} "
                f"| validation {losses['validation']:.4f} | lr {learning_rate:.2e}"
            )
            if losses["validation"] < best_validation:
                best_validation = losses["validation"]
                _save_checkpoint(output_dir / "best.pt", {
                    "iteration": iteration,
                    "model_config": model_cfg.to_dict(),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_validation_loss": best_validation,
                    "seed": seed,
                    "training_config": train_cfg,
                    "data_manifest": data_manifest,
                    "numpy_rng_state": np_rng.bit_generator.state,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": (
                        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                    ),
                })
        with log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
        if iteration % int(train_cfg["checkpoint_interval"]) == 0 or iteration == max_iters:
            _save_checkpoint(output_dir / "latest.pt", {
                "iteration": iteration,
                "model_config": model_cfg.to_dict(),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_validation_loss": best_validation,
                "seed": seed,
                "training_config": train_cfg,
                "data_manifest": data_manifest,
                "numpy_rng_state": np_rng.bit_generator.state,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                ),
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or cuda")
    parser.add_argument("--resume", type=Path, help="resume from latest.pt or best.pt")
    args = parser.parse_args()
    train(args.config, args.device, args.resume)


if __name__ == "__main__":
    main()
