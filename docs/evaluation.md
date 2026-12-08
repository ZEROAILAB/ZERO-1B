# Evaluation protocol

Token loss and token perplexity depend on tokenizer choice. Bits-per-byte (BPB) can support comparisons across tokenizer revisions when normalization and UTF-8 byte-counting conventions are identical.

Every report should include dataset name/version/license/split/hash, normalization rules, tokenizer revision, total negative log likelihood, token count, UTF-8 byte count, BPB, per-language breakdown, sample count, evaluation commands and raw artifacts.

Do not mix train and validation sources. Run contamination checks before benchmark or knowledge claims. A score without exact evaluation code and dataset version is not reproducible.
