# Architecture

## Implemented baseline

ZERO-1B currently contains a pre-normalized decoder-only Transformer:

- Token embeddings plus learned absolute position embeddings.
- Causal multi-head self-attention using PyTorch scaled-dot-product attention.
- GELU feed-forward blocks.
- LayerNorm before each sublayer and a final LayerNorm.
- Optional tied token embedding and language-model head weights.

The generation helper is a simple correctness baseline and recomputes the context at each step; it does not implement a KV cache.

## Parameter accounting

Use `zero1b inspect --config ...` to count parameters from the instantiated model. Do not infer the exact count from the repository name or configuration label.

## Planned architecture experiments

RoPE, RMSNorm, SwiGLU, grouped-query attention, KV caching and alternative attention backends are not part of this baseline yet. Each experiment needs explicit configuration, forward/gradient tests and matched evaluation budgets.
