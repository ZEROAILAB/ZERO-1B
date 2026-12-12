<div align="center">
  <img src="https://raw.githubusercontent.com/ZEROAILAB/ZEROAILAB/main/zero-ai-lab.svg" alt="ZERO AI Lab" width="300"/>
  <h1>ZERO-1B</h1>
  <p><strong>An inspectable decoder-only Transformer research implementation for Nepali language modeling.</strong></p>
  <p><strong>Code exists · 1.03B configuration is a design target · no trained ZERO-1B checkpoint is published</strong></p>
</div>

---

ZERO-1B is an original, compact PyTorch implementation intended to make model architecture, data preparation, training, and evaluation decisions understandable to future contributors. It provides a small smoke configuration and a larger parameter-counted configuration. It does not include a corpus, pretrained weights, or training results.

> **Research status:** The decoder, data tools, and training loop are implemented in this repository. The `nepali_1b.toml` configuration describes a roughly 1.03-billion-parameter target, not evidence that this model has been trained. No hardware throughput, loss curve, or downstream capability is claimed.

<p align="center"><img src="docs/transformer-concept.svg" alt="ZERO-1B decoder-only Transformer implementation diagram" width="100%"/></p>

## At a glance

| Component | Current design |
|---|---|
| Model | Decoder-only, causal self-attention, pre-LayerNorm residual blocks |
| Attention | Multi-head scaled dot-product attention through PyTorch SDPA |
| Position | Learned absolute position embeddings |
| Feed-forward | GELU MLP, configurable hidden width |
| Output | Next-token vocabulary logits; token/output weights tied by default |
| Data | Document-level train/validation split, uint16 token streams, tokenizer hash manifest |
| Training | AdamW, warmup then cosine decay, gradient accumulation/clipping, validation windows, atomic checkpoints |
| Status | Implementation is available; real corpus preparation, a full-scale run, and evaluation remain to be done |

## What is in this repository

```text
ZERO-1B/
├── configs/
│   ├── smoke.toml             # tiny loop/shape check; synthetic data only
│   └── nepali_1b.toml         # ~1.03B parameter design target
├── docs/
│   ├── reproducibility.md     # data, run records, and limitations
│   ├── transformer-concept.svg
│   └── transformer-primer.md  # vectors, attention, objective, references
├── scripts/
│   └── create_smoke_data.py   # deterministic non-linguistic token stream
├── src/zero1b/
│   ├── config.py              # validated config + parameter accounting
│   ├── model.py               # attention, MLP, block, decoder, generation
│   ├── prepare_data.py        # text/JSONL → train and validation IDs
│   ├── train.py               # training, evaluation, logs, checkpoints
│   └── generate.py            # checkpoint + matching tokenizer → text
└── tests/
    └── test_model.py
```

## Architecture and parameter count

For token IDs (x\in\mathbb{N}^{B\times T}), the embedding table (E\in\mathbb{R}^{V\times d}) and learned position table (P\in\mathbb{R}^{C\times d}) form the initial hidden states:

\[
h_t^{(0)}=E[x_t]+P[t].
\]

Each pre-LayerNorm block applies causal multi-head attention and a two-layer GELU feed-forward network with residual connections. For one attention head:

\[
\operatorname{Attn}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}}+M\right)V,
\]

where (M) masks future positions. The final projection gives logits over the vocabulary. Training shifts token windows by one position and minimizes cross-entropy:

\[
\mathcal{L}=-\frac{1}{N}\sum_{t=1}^{N}\log p_\theta(x_t\mid x_{<t}).
\]

For the supplied large configuration, (V=16{,}000), (C=2{,}048), (L=25), (d=1{,}792), (H=28), and feed-forward width (f=7{,}552). Head width is (d/H=64). Token/output embeddings are tied. The implementation computes **1,030,723,200 trainable parameters** from these settings without allocating the model; the test also compares the formula with an instantiated small model. This is an architecture count, not a trained checkpoint size or a compute estimate.

The architecture is a research choice, not the original Transformer configuration and not a copy of nanoGPT. For implementation details, see [the model source](src/zero1b/model.py), [the vector and Transformer primer](docs/transformer-primer.md), and [reproducibility notes](docs/reproducibility.md).

## Quick start: verify the training path

Python 3.11+ is required. A PyTorch 2.2+ installation with CPU support is enough for the small smoke configuration.

```bash
git clone https://github.com/ZEROAILAB/ZERO-1B.git
cd ZERO-1B
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/create_smoke_data.py --output data/bin --vocab-size 1024
zero1b-train --config configs/smoke.toml --device cpu
```

This uses deterministic random token IDs to exercise model shapes, loss, evaluation, logging, and checkpoint writes. The tokens are **not language data** and the run cannot support claims about Nepali, language quality, or model performance. Outputs are written under `out/smoke/` and `data/bin/`; both are ignored by Git.

Run the model tests with:

```bash
python -m pytest
```

## Prepare a real corpus

Install the optional tokenizer dependency and obtain a tokenizer JSON whose vocabulary matches the chosen model config. The ZERO Nepali tokenizer project is a possible source; review its data provenance and license notes before use.

```bash
python -m pip install -e '.[tokenizer]'
zero1b-prepare \
  --input /path/to/approved-nepali-documents.jsonl \
  --tokenizer /path/to/tokenizer.json \
  --text-field text \
  --validation-fraction 0.02 \
  --seed 42 \
  --output data/bin
```

JSONL input contains one JSON object per line, with text in the selected field. Plain UTF-8 text is also supported and uses blank lines as document boundaries. Complete documents are assigned to one split before tokenization; the preparation command records token counts and a SHA-256 hash of the tokenizer file. It does not certify source licenses, remove duplicates, or detect contamination. Keep restricted or private source text out of public repositories.

## Train and resume

The small smoke config is safe for a basic workstation. The larger config is **not** a promise that the run fits on one device or that its schedule is suitable for a real corpus.

```bash
zero1b-train --config configs/nepali_1b.toml --device cuda
zero1b-train --config configs/nepali_1b.toml --device cuda --resume out/nepali_1b/latest.pt
```

The script logs sampled train/validation cross-entropy to `metrics.jsonl`, saves `best.pt` when sampled validation loss improves, and periodically writes `latest.pt` using a temporary file followed by replacement. Checkpoints contain model and optimizer state, config, seed, RNG state, and available data manifest. They may contain optimizer state and must be handled as research artifacts, not published without review.

## Generate from a checkpoint

Use the exact tokenizer associated with training. If the preparation manifest was present, generation verifies the tokenizer SHA-256 as well as vocabulary size.

```bash
zero1b-generate \
  --checkpoint out/nepali_1b/best.pt \
  --tokenizer /path/to/tokenizer.json \
  --prompt 'नेपालको भाषा र प्रविधि' \
  --max-new-tokens 100 \
  --temperature 0.8 \
  --top-k 50
```

No released checkpoint is included, so generation requires a checkpoint produced by a local run.

## Compute and memory

The 1.03B config is intentionally resource-intensive. At 32-bit precision, model weights alone require about 4.1 GB in decimal units. Training also needs gradients, AdamW optimizer state, activations, temporary attention/workspace memory, and framework overhead; actual requirements are substantially higher and depend on batch size, context length, precision, and implementation. The config's batch and accumulation settings are starting values to review, not a hardware-tested recipe. Measure peak memory and throughput on the target device before planning a run.

## Evaluation and claim boundaries

The included validation loss is next-token cross-entropy over random windows in the supplied validation stream. It is a training diagnostic, not a task benchmark. It does not establish factual accuracy, reasoning, instruction following, safety, fluency, or comparative quality. A research release should add a documented held-out dataset, baselines, exact tokenization, contamination review, task-specific metrics, uncertainty, hardware, and reproducible commands before reporting model claims.

## References

- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762), Transformer architecture background.
- Sennrich, Haddow, and Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/), subword-tokenization background.
- [PyTorch scaled dot-product attention documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), API used by the implementation.

## Contributing

Contributions that improve readability, reproducibility, Nepali language coverage, or scientific evaluation are welcome. Include the exact config and data provenance for research changes. Do not publish private data, credentials, unlicensed corpora, checkpoints with sensitive training content, or unverified performance claims. See [LICENSE](LICENSE).
