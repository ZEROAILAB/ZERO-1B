"""Generate text from a trained checkpoint and matching tokenizer JSON."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .config import ModelConfig
from .model import ZEROTransformer
from .train import choose_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = ModelConfig.from_dict(checkpoint["model_config"])
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("tokenizer vocabulary size does not match the model checkpoint")
    data_manifest = checkpoint.get("data_manifest") or {}
    expected_hash = data_manifest.get("tokenizer_sha256")
    if expected_hash:
        actual_hash = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError("tokenizer file hash does not match the training data manifest")
    model = ZEROTransformer(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    prompt_ids = tokenizer.encode(args.prompt).ids
    if not prompt_ids:
        raise ValueError("prompt must encode to at least one token")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(tokenizer.decode(output[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
