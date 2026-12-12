# Transformer and vector primer

**Status: educational background and design questions.** ZERO-1B currently has no model code or selected architecture. This document explains a common decoder-only Transformer design so future contributors can reason about choices; it is not a specification of a completed ZERO model.

## From text to vectors

A tokenizer maps a string to IDs (x_1,\ldots,x_T\), where (x_t\in\{0,\ldots,V-1\}), (V) is vocabulary size, and (T) is sequence length. A learned embedding table (E\in\mathbb{R}^{V\times d}\) maps each ID to a (d)-dimensional vector (e_t=E[x_t]\). A vector is a coordinate representation learned by an optimization process; its coordinates do not have standalone semantic labels.

Position information is added because self-attention alone does not encode sequence order. One common form is learned position embeddings (P\in\mathbb{R}^{C\times d}\), producing (h_t^{(0)}=E[x_t]+P[t]\), with maximum context (C). Other choices include sinusoidal position encodings or rotary transforms; no choice has been made for this repository.

## Self-attention

Given hidden states (H\in\mathbb{R}^{T\times d}\), learned projections produce queries, keys, and values: (Q=HW_Q\), (K=HW_K\), (V=HW_V\). Attention computes a weighted combination of value vectors:

\[
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V.
\]

Here (d_k) is the key width, and (M) is a mask. For causal language modeling, entries that would expose future positions are set to negative infinity before softmax. Multi-head attention repeats the calculation in several learned subspaces and combines the results. The original Transformer paper describes encoder-decoder translation; a decoder-only causal language model is a related architecture family, not the exact original model.

## Decoder block and objective

A typical decoder block contains masked self-attention, residual connections, normalization, and a feed-forward network. A next-token model produces a distribution (p_\theta(x_t\mid x_{<t})) and is trained with cross-entropy:

\[
\mathcal{L}(\theta)=-\frac{1}{N}\sum_{t=1}^{N}\log p_\theta(x_t\mid x_{<t}).
\]

Lower loss on one held-out token stream indicates better prediction under that tokenization and distribution. It does not alone establish usefulness, factual reliability, safety, or quality on other languages and tasks.

## Parameter and compute budgeting

For a conventional decoder with width (d), feed-forward width (f), (L) layers, vocabulary (V), and context capacity (C), a rough parameter budget is

\[
P\approx Vd+Cd+L(4d^2+2df)+P_{norm,bias}.
\]

This assumes a four-projection attention block, a two-layer feed-forward network, learned token and position embeddings, and tied token/output weights counted once. Untied output weights add approximately (Vd). Exact counts depend on biases, normalization, embeddings, and implementation details. A billion-parameter target cannot be translated to one unique architecture without choosing these variables.

Dense self-attention has sequence-length compute and attention-score memory that scale approximately quadratically in (T). Training requirements also depend on batch size, precision, optimizer states, activation checkpointing, hardware, and implementation. Do not publish a GPU requirement until measured with a defined configuration.

## Questions a design proposal must answer

1. Which languages, domains, and tasks are in scope, and what evidence supports the data mixture?
2. How are sources licensed, deduplicated, filtered, split, and audited for leakage or personal data?
3. Which tokenizer version and vocabulary are used? How are Nepali orthography and code-switching evaluated?
4. What architecture, context length, parameter count, positional method, and normalization are selected, and why?
5. Which objective, optimizer, schedule, initialization, seeds, and stopping rule are used?
6. What validation protocol, baselines, task suites, uncertainty estimates, and contamination checks are planned?
7. What hardware and wall-clock measurements establish memory, throughput, and cost?
8. How will training artifacts, licenses, safety limits, and model release terms be documented?

## Reference diagram

<p align="center"><img src="transformer-concept.svg" alt="Conceptual decoder-only Transformer educational diagram" width="100%"/></p>

## References

- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Original Transformer encoder-decoder for sequence transduction; use it as architecture background, not evidence about ZERO-1B.
- Sennrich, Haddow, and Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/). Subword segmentation background; it does not establish that one tokenizer is best for Nepali.
