from __future__ import annotations

import argparse
import json

import torch

from zero1b.config import ModelConfig
from zero1b.model import ZERO1B, count_parameters_from_config
from zero1b.training.trainer import train


def main() -> None:
    parser = argparse.ArgumentParser(prog="zero1b")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser(
        "inspect", help="count model parameters without allocation"
    )
    inspect_parser.add_argument("--config", default="configs/zero1b_base.json")

    smoke_parser = commands.add_parser("smoke", help="run a forward/backward smoke test")
    smoke_parser.add_argument("--config", default="configs/smoke.json")
    smoke_parser.add_argument("--device", default="cpu")

    train_parser = commands.add_parser("train", help="run single-device pretraining")
    train_parser.add_argument("--config", default="configs/zero1b_base.json")
    train_parser.add_argument("--data-dir", required=True)
    train_parser.add_argument("--out-dir", default="runs/zero1b")
    train_parser.add_argument("--steps", type=int, required=True)
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4)
    train_parser.add_argument("--min-lr", type=float, default=3e-5)
    train_parser.add_argument("--warmup-steps", type=int, default=10)
    train_parser.add_argument("--grad-accum-steps", type=int, default=1)
    train_parser.add_argument("--eval-interval", type=int, default=50)
    train_parser.add_argument("--eval-batches", type=int, default=10)
    train_parser.add_argument("--device", default="cpu")
    train_parser.add_argument("--seed", type=int, default=1337)
    train_parser.add_argument("--resume", default=None)

    args = parser.parse_args()
    config = ModelConfig.from_json(args.config)

    if args.command == "inspect":
        count = count_parameters_from_config(config)
        print(json.dumps({
            "parameters": count,
            "parameters_millions": round(count / 1_000_000, 3),
            "fp32_weight_gib": round(count * 4 / (1024 ** 3), 3),
            "bf16_weight_gib": round(count * 2 / (1024 ** 3), 3),
            "note": (
                "Weight storage only; training also needs gradients, "
                "optimizer states and activations."
            ),
            "config": config.to_dict(),
        }, indent=2))
    elif args.command == "smoke":
        device = torch.device(args.device)
        model = ZERO1B(config).to(device)
        length = min(8, config.context_length)
        sample = torch.randint(0, config.vocab_size, (2, length), device=device)
        logits, loss = model(sample, sample)
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError("smoke test produced an invalid loss")
        loss.backward()
        print(f"Smoke test passed: logits={tuple(logits.shape)}, device={device}")
    elif args.command == "train":
        checkpoint = train(
            config, data_dir=args.data_dir, out_dir=args.out_dir, steps=args.steps,
            batch_size=args.batch_size, learning_rate=args.learning_rate,
            min_lr=args.min_lr, warmup_steps=args.warmup_steps,
            grad_accum_steps=args.grad_accum_steps, eval_interval=args.eval_interval,
            eval_batches=args.eval_batches, device_name=args.device,
            seed=args.seed, resume=args.resume,
        )
        print(f"Training complete. Latest checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
