# Data preparation and experiment records

## Data format

Training consumes `train.bin` and `validation.bin`, each a contiguous stream of little-endian unsigned 16-bit tokenizer IDs. The selected vocabulary must fit in 65,536 IDs. `zero1b-prepare` accepts UTF-8 plain text split into documents by blank lines, or JSONL with one document per record and a configurable text field. It assigns complete documents to train or validation before tokenization, appends the required `<EOS>` token to preserve document boundaries, and writes a manifest with the tokenizer file's SHA-256 hash.

The document-level split avoids putting the same input document in both splits, but it does not detect duplicate or near-duplicate content, source overlap, test contamination, or domain imbalance. Audit those properties before a research run. The manifest records file names and counts; maintainers should also archive source revision, acquisition date, license, preprocessing notes, and checksums for the original source outside the generated directory.

## Synthetic smoke stream

`scripts/create_smoke_data.py` creates pseudorandom IDs for checking tensor shapes, loss calculation, checkpointing, and the training loop. The IDs are not text, have no linguistic structure, and must never be used for a language-model result or an example of generation quality.

## Experiment record

For each real run, retain the git commit, config file, Python/PyTorch/NumPy/Tokenizers versions, tokenizer hash, data manifest, hardware, precision mode, effective batch size, training log, checkpoint hash, and exact evaluation command. Distinguish run duration and hardware measurements from estimates. Do not overwrite a checkpoint that is the only record of a completed run.

Validation loss is sampled from random windows in the validation stream. It is useful for monitoring optimization, but it is not a task benchmark and the current script does not provide confidence intervals, contamination checks, or document-level aggregation. Compare models only with the same held-out corpus, tokenizer, window procedure, and protocol.
