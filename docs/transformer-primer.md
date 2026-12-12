# Transformer, vectors, and the ZERO-1B implementation

**Status:** This note describes the implemented decoder-only PyTorch prototype and its design alternatives. The supplied ~1.03B configuration has not been trained.

## From text to vectors

A tokenizer maps text to IDs \(x_1,\ldots,x_T\), where \(x_t\in\{0,\ldots,V-1\}\), \(V\) is vocabulary size, and \(T\) is sequence length. A learned embedding table \(E\in\mathbb{R}^{V\times d}\) maps each ID to a \(d\)-dimensional vector \(e_t=E[x_t]\). These vector coordinates are learned parameters; they have no standalone semantic labels.

This implementation adds learned position vectors \(P\in\mathbb{R}^{C\times d}\) because self-attention alone does not encode sequence order:

\[
h_t^{(0)}=E[x_t]+P[t].
\]

Here \(C\) is the configured context limit. Sinusoidal encodings and rotary transforms are possible alternatives, not current features.

## Causal self-attention

For hidden states \(H\in\mathbb{R}^{B\times T\times d}\), learned projections produce queries, keys, and values. For one head:

\[
Q=HW_Q,\quad K=HW_K,\quad V=HW_V,
\qquad
\operatorname{Attn}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}}+M\right)V.
\]

\(d_h=d/H\) is the head width and \(M\) masks future positions with negative infinity before softmax. The code splits the model width into heads and delegates the causal attention calculation to PyTorch's scaled dot-product attention API. The original Transformer paper describes an encoder-decoder sequence-transduction architecture; this implementation is a decoder-only causal model, a related but distinct design.

## Decoder block and objective

Each block is pre-LayerNorm: normalized hidden states pass through causal multi-head attention, then through a two-layer GELU MLP, with a residual connection around each sublayer. MLP width \(f\) is configurable and defaults to \(4d\). The last layer projects to vocabulary logits; the output matrix is tied to token embeddings by default.

Training shifts each token window by one position and minimizes next-token cross-entropy:

\[
\mathcal{L}(\theta)=-\frac{1}{N}\sum_{t=1}^{N}\log p_\theta(x_t\mid x_{<t}).
\]

Loss measures prediction on the selected token stream. It does not by itself establish factuality, reasoning, safety, instruction following, or quality outside that distribution.

## Parameter accounting

For width \(d\), MLP width \(f\), \(L\) layers, vocabulary \(V\), and context capacity \(C\), the leading parameter count with tied input/output weights is

\[
P\approx Vd+Cd+L(4d^2+2df)+P_{bias,norm}.
\]

Untied output weights add about \(Vd\). Exact counts also depend on biases and normalization; `ModelConfig.parameter_count()` includes these terms for this implementation.

The supplied `configs/nepali_1b.toml` uses \(V=16{,}000\), \(C=2{,}048\), \(L=25\), \(d=1{,}792\), 28 heads of width 64, and MLP width 7,552. Its exact configured count is **1,030,723,200 parameters**. This count can be computed without allocating the model. It is not a checkpoint size or a training result.

Dense self-attention's operations and attention-score memory grow approximately quadratically with sequence length \(T\). Actual training memory also includes parameters, gradients, optimizer states, activations, temporary workspaces, and framework overhead. Measure hardware needs on a specified setup; do not infer a GPU requirement from parameter count alone.

## Design questions for future experiments

1. Which licensed, documented Nepali and multilingual data sources support the intended use?
2. How will deduplication, train/validation/test splits, contamination, and language variety be audited?
3. Which tokenizer revision is used, and does its vocabulary size match the model config?
4. Are learned positions, context length, MLP width, initialization, and tied embeddings appropriate for the task?
5. Which optimizer, schedule, precision, effective batch size, stopping rule, and compute budget are justified?
6. Which baselines and task-specific metrics test language coverage, generation, factuality, and safety?
7. Which run logs and hashes are needed for another contributor to reproduce a result?

## Architecture diagram

<p align="center"><img src="transformer-concept.svg" alt="Implemented ZERO-1B decoder-only Transformer architecture" width="100%"/></p>

## References

- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762), original encoder-decoder Transformer paper.
- Sennrich, Haddow, and Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/), subword segmentation background.
- [PyTorch scaled dot-product attention documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), API used in the source.
