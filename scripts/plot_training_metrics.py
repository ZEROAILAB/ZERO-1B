#!/usr/bin/env python3
"""Plot actual ZERO-1B JSONL training metrics; no synthetic data is generated."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_metrics(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(record, dict) or "step" not in record:
                raise ValueError(f"Line {line_number} must be an object with a 'step' field")
            records.append(record)
    if not records:
        raise ValueError(f"No metric records found in {path}")
    return records


def plot_metrics(records: list[dict], output_dir: Path) -> list[Path]:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Matplotlib is required. Install it with: python -m pip install -e '.[viz]'"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    train_rows = [
        (int(row["step"]), float(row["train_loss"]))
        for row in records
        if row.get("train_loss") is not None
    ]
    val_rows = [
        (int(row["step"]), float(row["val_loss"]))
        for row in records
        if row.get("val_loss") is not None
    ]
    if train_rows or val_rows:
        fig, ax = plt.subplots(figsize=(9, 5))
        if train_rows:
            ax.plot([x for x, _ in train_rows], [y for _, y in train_rows], label="train loss")
        if val_rows:
            ax.plot(
                [x for x, _ in val_rows],
                [y for _, y in val_rows],
                marker="o",
                label="validation loss",
            )
        ax.set_xlabel("Training step")
        ax.set_ylabel("Loss (nats per token)")
        ax.set_title("ZERO-1B training metrics")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        path = output_dir / "loss.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        outputs.append(path)

    lr_rows = [
        (int(row["step"]), float(row["learning_rate"]))
        for row in records
        if row.get("learning_rate") is not None
    ]
    if lr_rows:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot([x for x, _ in lr_rows], [y for _, y in lr_rows])
        ax.set_xlabel("Training step")
        ax.set_ylabel("Learning rate")
        ax.set_title("ZERO-1B learning-rate schedule")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        path = output_dir / "learning_rate.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        outputs.append(path)

    if not outputs:
        raise ValueError("No train_loss, val_loss or learning_rate values found in metrics")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, help="Path to trainer metrics.jsonl")
    parser.add_argument("--out-dir", type=Path, default=Path("plots"))
    args = parser.parse_args()
    records = load_metrics(args.metrics)
    for output in plot_metrics(records, args.out_dir):
        print(output)


if __name__ == "__main__":
    main()
