# Mathematics behind ZERO-1B

This is a practical mathematics companion for developers entering language-model research. Symbols follow common linear-algebra and Transformer notation. Shapes are included because many implementation bugs are dimension mistakes wearing a fake moustache.

## 1. Scalars, vectors and matrices

- Scalar: one number, such as a learning rate \(\eta\).
- Vector: an ordered list of \(d\) values, written \(x\in\mathbb{R}^{d}\).
- Matrix: a rectangular array, written \(W\in\mathbb{R}^{m\times n}\).
- Tensor: a generalization to three or more dimensions.

A batch of token embeddings is commonly represented as \(X\in\mathbb{R}^{B\times T\times D}\), where \(B\) is batch size, \(T\) is sequence length and \(D\) is hidden width.

![Coordinate geometry diagram](../assets/diagrams/coordinate-geometry.svg)

For a 2D vector \(v=(x,y)\), its Euclidean length is:

\[
\lVert v\rVert_2=\sqrt{x^2+y^2}
\]

The dot product of \(a,b\in\mathbb{R}^{d}\) is:

\[
a\cdot b=\sum_{i=1}^{d}a_i b_i
\]

It measures alignment as well as magnitude. In attention, query-key dot products become compatibility scores.

## 2. Matrix multiplication and linear maps

If \(A\in\mathbb{R}^{m\times n}\) and \(B\in\mathbb{R}^{n\times p}\), then \(C=AB\in\mathbb{R}^{m\times p}\):

\[
C_{ij}=\sum_{k=1}^{n}A_{ik}B_{kj}
\]

The inner dimensions must match. A linear layer typically applies:

\[
Y=XW+b
\]

where \(X\in\mathbb{R}^{B\times T\times D_{in}}\), \(W\in\mathbb{R}^{D_{in}\times D_{out}}\), and \(Y\in\mathbb{R}^{B\times T\times D_{out}}\).

![Matrix multiplication schematic](../assets/diagrams/matrix-multiplication.svg)

## 3. Embeddings

A tokenizer maps text to integer token IDs. An embedding table \(E\in\mathbb{R}^{V\times D}\) maps each ID to a learned vector, where \(V\) is vocabulary size and \(D\) is hidden width.

For token ID \(i\), its embedding is row \(E_i\). The embedding lookup is not a one-hot vector multiplied explicitly in normal implementations; it is an indexed table lookup.

## 4. Self-attention

Given hidden states \(X\), learned projections produce:

\[
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
\]

Scaled dot-product attention is:

\[
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V
\]

where \(d_k\) is the key dimension and \(M\) is an optional mask. The scale controls the magnitude of dot products; the mask prevents prohibited positions from receiving attention.

![Causal attention matrix](../assets/diagrams/attention-matrix.svg)

For autoregressive language modelling, the causal rule allows position \(i\) to attend to positions \(j\leq i\), not future positions \(j>i\). In a simple visual mask, allowed cells are below and including the diagonal.

The attention matrix for one head has shape \(T\times T\). Its quadratic size is one reason long contexts are computationally expensive.

## 5. Position information and rotation matrices

The current ZERO-1B baseline uses learned absolute position embeddings. Rotary Position Embedding (RoPE) is a research candidate, not implemented in the current baseline.

A 2D rotation by angle \(\theta\) is:

\[
R(\theta)=
\begin{pmatrix}
\cos\theta & -\sin\theta\\
\sin\theta & \cos\theta
\end{pmatrix}
\]

and rotates a vector:

\[
v'=R(\theta)v
\]

RoPE applies rotations to pairs of query/key coordinates with position-dependent angles. Its purpose is to encode relative position information through the attention dot product. See the original [RoFormer paper](https://arxiv.org/abs/2104.09864) and the [positional encoding research note](research-library.md).

## 6. Residual connections and normalization

A residual path adds a block's input to its transformed output:

\[
y=x+f(x)
\]

Pre-normalization applies normalization before the attention or MLP sublayer. The current baseline uses LayerNorm. RMSNorm is a candidate for controlled comparison, not an assumed improvement.

## 7. Feed-forward network

The current baseline uses a GELU feed-forward block:

\[
\operatorname{MLP}(x)=W_2\,\operatorname{GELU}(W_1x+b_1)+b_2
\]

The intermediate width is often larger than the model hidden width. SwiGLU is a planned architecture experiment.

## 8. Language-model objective

For next-token prediction, the model estimates a distribution over the next token. Given target token \(y_t\), cross-entropy loss is:

\[
\mathcal{L}=-\frac{1}{N}\sum_{t=1}^{N}\log p_\theta(y_t\mid y_{<t})
\]

Lower validation loss on the same data and tokenizer is useful evidence of improved next-token prediction, but it does not alone establish factuality, reasoning, safety or broad language capability.

Perplexity is commonly:

\[
\operatorname{PPL}=\exp(\mathcal{L})
\]

Bits per byte (BPB) can help compare tokenizers when byte counting, text normalization and evaluation data are held consistent:

\[
\operatorname{BPB}=\frac{\text{negative log-likelihood in bits}}{\text{number of UTF-8 bytes}}
\]

## 9. Optimization and gradients

Gradient descent updates parameters:

\[
\theta_{t+1}=\theta_t-\eta\nabla_\theta\mathcal{L}
\]

where \(\eta\) is the learning rate. AdamW adds adaptive moment estimates and decoupled weight decay. The current trainer uses AdamW as its baseline.

## 10. Shapes cheat sheet

| Quantity | Typical shape |
|---|---|
| Token IDs | \((B,T)\) |
| Hidden states | \((B,T,D)\) |
| Embedding table | \((V,D)\) |
| Q, K, V per head | \((B,H,T,d_k)\) |
| Attention scores per head | \((B,H,T,T)\) |
| Vocabulary logits | \((B,T,V)\) |
| Causal mask | \((T,T)\) |

Always write down dimensions before changing a tensor operation. Validate shape, dtype, device, gradient flow and numerical finiteness in tests.
