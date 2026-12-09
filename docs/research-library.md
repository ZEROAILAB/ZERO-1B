# Research library

A curated starting point for reading and implementation. These references are not endorsements of every technique, and citing a paper does not mean ZERO-1B has implemented it.

## Foundations

1. **Attention Is All You Need** — Vaswani et al. (2017). Original Transformer architecture and scaled dot-product attention. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
2. **nanoGPT** — a compact, inspectable GPT training codebase. [GitHub](https://github.com/karpathy/nanoGPT)
3. **nanochat** — an end-to-end educational reference covering tokenizer, pretraining, fine-tuning, evaluation and inference. [GitHub](https://github.com/karpathy/nanochat)

## Architecture and efficiency

4. **RoFormer: Enhanced Transformer with Rotary Position Embedding** — Su et al. (2021). [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
5. **Root Mean Square Layer Normalization** — Zhang and Sennrich (2019). [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
6. **GLU Variants Improve Transformer** — Shazeer (2020). [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
7. **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** — Ainslie et al. (2023). [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
8. **FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning** — Dao (2023). [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
9. **PyTorch Transformer building blocks** — official documentation for SDPA, nested tensors, compilation and FlexAttention. [PyTorch tutorial](https://docs.pytorch.org/tutorials/intermediate/transformer_building_blocks.html)

## Tokenizers and data

10. **Hugging Face Tokenizers pipeline** — pre-tokenization, models, post-processing and decoding. [Documentation](https://huggingface.co/docs/tokenizers/main/guides/pipeline)
11. **BPE tokenization** — training algorithm and practical explanation. [Hugging Face course](https://huggingface.co/docs/course/chapter6/5)
12. **Tokenizer trainer API** — vocabulary size, special tokens and initial alphabet. [API reference](https://huggingface.co/docs/tokenizers/python/latest/api/reference.html)

## Measurement and reproducibility

13. **MLPerf Training** — standardized benchmark methodology and quality targets. Use its rules when comparing published benchmark claims; do not compare unlike setups. [MLCommons benchmarks](https://mlcommons.org/benchmarks/training/)
14. **Scaling Laws for Neural Language Models** — Kaplan et al. (2020). [arXiv:2001.08361](https://arxiv.org/abs/2001.08361)
15. **Training Compute-Optimal Large Language Models** — Hoffmann et al. (2022). [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)

## ZERO reading sequence

1. Transformer paper, then the current [architecture guide](architecture.md).
2. PyTorch SDPA documentation, then inspect `src/zero1b/model/transformer.py`.
3. Tokenizers pipeline and BPE guide, then inspect the tokenizer scripts.
4. Read [mathematics](mathematics.md), [evaluation](evaluation.md) and [data governance](data-governance.md).
5. Read architecture-efficiency papers one at a time and create a controlled experiment proposal before changing the baseline.

## Research note template

For each paper, record:
- bibliographic details and version;
- problem being addressed;
- proposed method and assumptions;
- benchmark/data/hardware used;
- reported gains and limitations;
- relevance to ZERO's current bottleneck;
- implementation cost and compatibility;
- test plan and matched-budget comparison;
- decision: reject, defer, prototype or adopt.

Prefer original papers, official project documentation and reproducible code. Secondary explainers are useful for intuition but should not replace primary sources in a technical claim.
