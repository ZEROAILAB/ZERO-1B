# Research directions

These are experiments to evaluate, not upgrades presumed to be superior.

## References

- [nanoGPT](https://github.com/karpathy/nanoGPT): compact and inspectable GPT training reference.
- [nanochat](https://github.com/karpathy/nanochat): end-to-end reference spanning tokenizer, pretraining, fine-tuning, evaluation and inference.
- [FlashAttention-3](https://arxiv.org/abs/2407.08608): hardware-aware attention techniques for Hopper-class GPUs; optional backend, not a portable default.
- [Megatron parallelism guide](https://docs.nvidia.com/megatron/parallelism-guide): data, tensor, pipeline, context and expert parallelism.
- [Muon](https://github.com/KellerJordan/Muon): optimizer research candidate to compare with AdamW under matched budgets.

## ZERO experiment priorities

1. **Tokenizer:** compare bytes/token, fertility and round-trip behavior for Nepali Devanagari, Romanized Nepali, Sanskrit, Maithili, Bhojpuri, Newari, Tamang, Tharu, Gurung and English.
2. **Architecture:** compare learned positions vs RoPE, LayerNorm vs RMSNorm, GELU vs SwiGLU, and MHA vs GQA one variable at a time.
3. **Optimization:** retain AdamW as the reference; compare alternatives on identical data, tokens and compute.
4. **Attention:** keep PyTorch SDPA as a portable fallback; add optimized kernels only with capability detection and parity tests.
5. **Scaling:** report validation BPB against tokens, FLOPs, wall-clock, parameter count and hardware.
6. **Parallelism:** prove single-device correctness first, then DDP, then FSDP/tensor/pipeline parallelism where profiling justifies it.

A technique becomes a default only after correctness tests, reproducible comparisons, hardware profiling and documented fallback behavior.
