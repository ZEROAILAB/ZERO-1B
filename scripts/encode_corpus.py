from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def encode_file(tokenizer: Tokenizer, source: Path, destination: Path) -> int:
    count = 0
    with destination.open("wb") as output:
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                token_ids = tokenizer.encode(line).ids
                if token_ids:
                    np.asarray(token_ids, dtype=np.uint16).tofile(output)
                    count += len(token_ids)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode text into flat uint16 token streams.")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--train-text", required=True)
    parser.add_argument("--val-text", required=True)
    parser.add_argument("--output-dir", default="data/tokens")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(args.tokenizer)
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size > 65536:
        raise ValueError("uint16 storage supports vocabularies up to 65,536 entries")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_count = encode_file(tokenizer, Path(args.train_text), output / "train.bin")
    val_count = encode_file(tokenizer, Path(args.val_text), output / "val.bin")
    if train_count < 2 or val_count < 2:
        raise ValueError("Train and validation text must each encode to at least 2 tokens")
    print(f"train_tokens={train_count} val_tokens={val_count} output={output}")


if __name__ == "__main__":
    main()
