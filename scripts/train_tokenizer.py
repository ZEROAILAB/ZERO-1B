from __future__ import annotations

import argparse
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def iter_text(paths: list[Path]):
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield line


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer.")
    parser.add_argument("--input", nargs="+", required=True, help="UTF-8 text files")
    parser.add_argument("--output", default="artifacts/tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=16000)
    args = parser.parse_args()
    if args.vocab_size < 260:
        parser.error("--vocab-size should be at least 260 for byte-level BPE plus special tokens")

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["[UNK]", "[BOS]", "[EOS]", "[PAD]"],
        show_progress=True,
    )
    paths = [Path(item) for item in args.input]
    tokenizer.train_from_iterator(iter_text(paths), trainer=trainer)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output))
    print(f"Saved {output}; vocabulary={tokenizer.get_vocab_size()}")


if __name__ == "__main__":
    main()
