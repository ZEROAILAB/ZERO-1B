#!/usr/bin/env python3
"""Create deterministic synthetic token streams for checking the training loop."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/bin"))
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--train-tokens", type=int, default=4096)
    parser.add_argument("--validation-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.vocab_size <= 65_536:
        parser.error("vocab-size must be between 1 and 65,536")
    if args.train_tokens <= 0 or args.validation_tokens <= 0:
        parser.error("token counts must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for name, count in (("train", args.train_tokens), ("validation", args.validation_tokens)):
        tokens = rng.integers(0, args.vocab_size, count, dtype=np.uint16)
        tokens.astype("<u2", copy=False).tofile(args.output / f"{name}.bin")
    print(
        "Wrote synthetic streams. They validate the training path only; "
        "they are not language data and cannot support model-quality claims."
    )


if __name__ == "__main__":
    main()
