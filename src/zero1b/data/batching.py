from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_token_data(path: str | Path) -> np.memmap:
    """Load a uint16 token stream written by scripts/encode_corpus.py."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Token file not found: {path}")
    if path.stat().st_size < 2 * np.dtype(np.uint16).itemsize:
        raise ValueError(f"Token file must contain at least 2 uint16 tokens: {path}")
    return np.memmap(path, dtype=np.uint16, mode="r")


def sample_batch(
    data: np.ndarray, batch_size: int, context_length: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if batch_size <= 0 or context_length <= 0:
        raise ValueError("batch_size and context_length must be positive")
    max_start = len(data) - context_length - 1
    if max_start < 0:
        raise ValueError(
            f"Need at least context_length + 1 ({context_length + 1}) tokens; got {len(data)}"
        )
    starts = np.random.randint(0, max_start + 1, size=batch_size)
    inputs = np.stack([
        np.asarray(data[i : i + context_length], dtype=np.int64) for i in starts
    ])
    targets = np.stack([
        np.asarray(data[i + 1 : i + context_length + 1], dtype=np.int64) for i in starts
    ])
    return (
        torch.from_numpy(inputs).to(device=device, dtype=torch.long),
        torch.from_numpy(targets).to(device=device, dtype=torch.long),
    )
