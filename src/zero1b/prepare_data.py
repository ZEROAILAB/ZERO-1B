"""Encode document-separated UTF-8 text into leakage-aware token streams."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def _documents(path: Path, text_field: str):
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict) or not isinstance(record.get(text_field), str):
                    raise ValueError(f"line {line_number} must contain text field {text_field!r}")
                text = record[text_field].strip()
                if text:
                    yield text
    else:
        # Plain text is split on blank-line document boundaries.
        chunks: list[str] = []
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    chunks.append(line.rstrip())
                elif chunks:
                    yield "\n".join(chunks)
                    chunks.clear()
        if chunks:
            yield "\n".join(chunks)


def prepare_data(
    input_path: Path,
    tokenizer_path: Path,
    output_dir: Path,
    validation_fraction: float = 0.02,
    seed: int = 42,
    text_field: str = "text",
) -> dict[str, int | float | str]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size > 65_536:
        raise ValueError("uint16 token files require a vocabulary of at most 65,536 IDs")
    eos_id = tokenizer.token_to_id("<EOS>")
    if eos_id is None:
        raise ValueError(
            "tokenizer must define the <EOS> special token to preserve document boundaries"
        )
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "validation": 0}
    documents = {"train": 0, "validation": 0}
    paths = {split: output_dir / f"{split}.bin" for split in counts}

    with paths["train"].open("wb") as train_file, paths["validation"].open("wb") as val_file:
        files = {"train": train_file, "validation": val_file}
        for text in _documents(input_path, text_field):
            split = "validation" if rng.random() < validation_fraction else "train"
            ids = tokenizer.encode(text).ids
            ids.append(eos_id)
            if not ids:
                continue
            np.asarray(ids, dtype="<u2").tofile(files[split])
            counts[split] += len(ids)
            documents[split] += 1

    if not documents["train"] or not documents["validation"]:
        raise ValueError(
            "split produced an empty partition; provide more documents or adjust the fraction"
        )

    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    manifest: dict[str, int | float | str] = {
        "format": "little-endian uint16 token IDs",
        "input_name": input_path.name,
        "tokenizer_name": tokenizer_path.name,
        "tokenizer_sha256": tokenizer_hash,
        "vocab_size": vocab_size,
        "validation_fraction": validation_fraction,
        "seed": seed,
        "train_documents": documents["train"],
        "validation_documents": documents["validation"],
        "train_tokens": counts["train"],
        "validation_tokens": counts["validation"],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="UTF-8 text or JSONL source")
    parser.add_argument(
        "--tokenizer", type=Path, required=True, help="Hugging Face Tokenizers JSON"
    )
    parser.add_argument("--output", type=Path, default=Path("data/bin"))
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--text-field", default="text", help="JSONL field containing document text")
    args = parser.parse_args()
    result = prepare_data(
        args.input,
        args.tokenizer,
        args.output,
        args.validation_fraction,
        args.seed,
        args.text_field,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
