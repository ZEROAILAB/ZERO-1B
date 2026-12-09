# Training

The repository contains a functional single-device training loop for correctness experiments and small-scale runs. It is not yet a distributed 1B-scale trainer.

## Token data format

The trainer expects two flat unsigned 16-bit token streams:

- `data-dir/train.bin`
- `data-dir/val.bin`

Create them with the scripts in `scripts/`. The tokenizer vocabulary must match `vocab_size` in the model configuration. The uint16 storage format supports up to 65,536 token IDs.

## Prepare data and run a tiny experiment

Install the data extra:

```bash
python -m pip install -e ".[dev,data]"
```

Train a tokenizer and encode text:

```bash
python scripts/train_tokenizer.py --input corpus/train.txt corpus/val.txt --output artifacts/tokenizer.json --vocab-size 260
python scripts/encode_corpus.py --tokenizer artifacts/tokenizer.json --train-text corpus/train.txt --val-text corpus/val.txt --output-dir data/tokens
```

The byte-level tokenizer reserves the initial 256-byte alphabet plus four special tokens in this tiny example. Use a model config with the exact vocabulary size reported by the tokenizer. The included smoke config uses vocabulary size 260 for this example.

```bash
zero1b train --config configs/smoke.json --data-dir data/tokens --out-dir runs/smoke --steps 100 --batch-size 2 --device cpu
```

For production tokenizers, create a matching model config and use an appropriately sized vocabulary.

## Implemented safeguards

- Deterministic Python, NumPy and PyTorch seeds.
- AdamW with cosine learning-rate schedule and warmup.
- Gradient accumulation and clipping.
- Periodic validation loss.
- Atomic local checkpoint replacement.
- Model, optimizer and RNG state in checkpoints for resume.
- JSONL metrics output and non-finite-loss checks.

## Before a long run

Run CPU smoke tests, overfit a tiny fixture, audit the data and tokenizer, estimate model/optimizer/activation memory, benchmark the target hardware and test checkpoint restart.

Checkpoint loading uses Python serialization. Load only checkpoints from trusted sources.
