# ZERO-1B glossary

| Term | Meaning |
|---|---|
| Ablation | An experiment that removes or changes one component to test its contribution. |
| AdamW | Adaptive optimizer with decoupled weight decay; current training baseline. |
| Attention | A weighted aggregation of value vectors based on query-key compatibility. |
| Batch size | Number of sequences processed together in one forward pass. |
| BPB | Bits per UTF-8 byte; a tokenizer-aware language-model metric under fixed conventions. |
| BPE | Byte-Pair Encoding, a subword tokenization algorithm. |
| Causal mask | A mask preventing a token from attending to future tokens. |
| Checkpoint | Saved model/optimizer/training state for recovery or evaluation. |
| Context length | Maximum number of tokens processed in one sequence. |
| DDP | DistributedDataParallel, PyTorch's data-parallel training wrapper. |
| Embedding | Learned vector representation associated with a token ID. |
| FSDP | FullyShardedDataParallel, which shards model state across workers. |
| Fertility | Number of tokens used to represent a text unit, often reported per word. |
| GQA | Grouped-query attention, sharing key/value heads across groups of query heads. |
| Gradient accumulation | Combining gradients from multiple microbatches before an optimizer update. |
| Hidden size | Width of each token representation inside the Transformer. |
| KV cache | Cached key/value tensors used to avoid recomputing prior tokens during autoregressive decoding. |
| LayerNorm | Normalization using mean and variance across selected dimensions. |
| MHA | Multi-head attention. |
| MLP | Feed-forward neural network block inside a Transformer layer. |
| MPS | Apple Metal Performance Shaders backend used by supported PyTorch operations. |
| Perplexity | Exponential of average token negative log-likelihood; tokenizer-dependent. |
| Pre-norm | Transformer design that normalizes inputs before attention/MLP sublayers. |
| RoPE | Rotary Position Embedding, injecting position through rotations of query/key coordinate pairs. |
| RMSNorm | Root Mean Square Layer Normalization. |
| SDPA | Scaled dot-product attention, exposed by PyTorch as a functional primitive. |
| SwiGLU | Gated feed-forward activation used in some Transformer variants. |
| Token | Unit produced by a tokenizer; may be a character fragment, word, punctuation or byte-level piece. |
| Tokenizer fertility | Token count per word or other defined text unit. |
| Validation loss | Loss on held-out data used to monitor generalization during training. |
| Vocabulary size | Number of token IDs available to a tokenizer/model. |
