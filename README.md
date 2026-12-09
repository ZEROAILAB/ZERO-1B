# ZERO-1B

<div align="center">
  <img src="assets/zero-mark.svg" alt="ZERO AI Lab mark" width="112" />
  <h2>ZERO-1B · Nepali-first Language Model Research</h2>
  <p><strong>ZERO AI LAB · NEPAL</strong></p>
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-8BB9CC?style=flat-square" alt="Apache 2.0" /></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-23384D?style=flat-square" alt="Python 3.10+"/>
    <img src="https://img.shields.io/badge/PyTorch-2.2%2B-E58E6A?style=flat-square" alt="PyTorch 2.2+"/>
    <img src="https://img.shields.io/badge/Status-Research%20Foundation-7696A8?style=flat-square" alt="Research foundation"/>
  </p>
  <p><em>Build carefully. Measure honestly. Make intelligence accessible.</em></p>
</div>

<p align="center">
  <img src="assets/zero1b-hero.svg" alt="ZERO-1B intelligence research visual" width="100%"/>
</p>

---

**ZERO-1B** is an open research-engineering project from **ZERO AI Lab, Nepal**. The project aims to build a reproducible language-model research stack with a Nepali-first, multilingual agenda.

> **Current status:** a tested software foundation and research workspace, not a pretrained model release. The configured 1B-class model has not been demonstrated to learn language capability. A model definition, smoke test, or falling toy-run loss is not evidence of useful language performance.

## Start here

| I want to… | Start with |
|---|---|
| Install ZERO-1B | [Installation guide](docs/installation.md) |
| Understand the model | [Architecture](docs/architecture.md) and [mathematics guide](docs/mathematics.md) |
| Run and modify the code | [Developer guide](docs/developer-guide.md) |
| Train a small experiment | [Training guide](docs/training.md) |
| Evaluate tokenizer/model quality | [Evaluation protocol](docs/evaluation.md) |
| Understand the research agenda | [Research roadmap](docs/research.md) and [research library](docs/research-library.md) |
| Understand project milestones and risks | [Founder guide](docs/founder-guide.md) |
| Reproduce a result | [Experiment template](docs/experiment-template.md) |
| Find technical terms | [Glossary](docs/glossary.md) |

## Visual research map

These are explanatory diagrams, not measured benchmark results. The attention map is a schematic causal mask; use the plotting utility to create charts from real run logs.

<p align="center">
  <img src="assets/diagrams/transformer-block.svg" alt="ZERO-1B decoder-only Transformer block diagram" width="760"/>
</p>

<p align="center">
  <img src="assets/diagrams/training-pipeline.svg" alt="ZERO-1B data and training pipeline" width="760"/>
</p>

See the [visual guide](docs/visual-guide.md) for every diagram and its meaning.

## What is implemented

| Layer | Current implementation |
|---|---|
| Model | Pre-norm decoder-only Transformer baseline |
| Attention | Causal multi-head attention through PyTorch scaled-dot-product attention |
| MLP / normalization | GELU MLP and LayerNorm |
| Positions | Learned absolute position embeddings |
| Tokenizer | BPE training and corpus encoding utilities |
| Data | Flat uint16 token streams and random contiguous batching |
| Training | Single-device AdamW, gradient accumulation, clipping, validation, JSONL metrics, atomic checkpoints and resume |
| Evaluation | Basic token-loss and tokenizer diagnostic helpers |
| Quality | CPU-first pytest suite and Ruff CI |

The current baseline does **not** yet include RoPE, RMSNorm, SwiGLU, GQA, a KV cache, mixed-precision training, distributed training, a production data governance pipeline, or a full benchmark suite. These are research milestones, not hidden features.

## Quick installation

Python 3.10+ is required. Install a PyTorch build appropriate for your hardware first; then install ZERO-1B.

```bash
git clone https://github.com/ZEROAILAB/ZERO-1B.git
cd ZERO-1B
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -e ".[dev,data,viz]"
```

For hardware-specific PyTorch installation, use the [official PyTorch selector](https://pytorch.org/get-started/locally/) and follow the complete [ZERO-1B installation guide](docs/installation.md).

Run quality checks and inspect the model configuration:

```bash
ruff check .
pytest
zero1b inspect --config configs/zero1b_base.json
zero1b smoke --config configs/smoke.json --device cpu
```

The checked-in base configuration calculates to **1,043,763,200 unique parameters**. This is a configuration-derived count, not a trained checkpoint or capability claim. The parameters alone require approximately 3.89 GiB in FP32 or 1.94 GiB in BF16; training requires substantially more memory for gradients, optimizer state, activations and runtime overhead. Do not launch the 1B configuration on a laptop without a hardware and memory plan.

## Generate scientific plots from real training logs

Install the optional visualization dependency with `python -m pip install -e ".[viz]"`, then run:

```bash
python scripts/plot_training_metrics.py runs/your-run/metrics.jsonl --out-dir runs/your-run/plots
```

The script reads the trainer's JSONL metrics and writes loss and learning-rate charts. It does not fabricate data or claim a benchmark score. See [visual guide](docs/visual-guide.md).

## Research principles

1. **Correctness before scale:** test small configurations before expensive runs.
2. **Language-aware measurement:** report Nepali and other target languages separately, including script and domain slices.
3. **Reproducibility:** version code, config, tokenizer, data manifest, environment, hardware and evaluation commands.
4. **Responsible data:** downloadable does not automatically mean legally or ethically usable.
5. **Controlled experiments:** change one major variable at a time and compare at matched data/compute budgets.
6. **Honest reporting:** publish negative results, uncertainty and limitations; never invent benchmarks.

## ZERO research languages

Priority research languages include Nepali, Maithili, Bhojpuri, Newari, Tamang, Tharu, Gurung and Sanskrit. Hindi and English are additional comparison languages. This is a research scope, not a claim that the current model supports them.

## Repository map

```text
.
├── assets/diagrams/        # explanatory SVG research diagrams
├── configs/                # base and smoke-test configurations
├── docs/                   # installation, math, architecture, research, founder/developer guides
├── scripts/                # tokenizer/data tools and real-log plotting
├── src/zero1b/
│   ├── model/              # Transformer implementation
│   ├── data/               # token streams and batching
│   ├── tokenizer/          # tokenizer diagnostics
│   ├── training/           # trainer, schedule and checkpoints
│   └── evaluation/         # evaluation metrics
└── tests/                  # CPU-first tests
```

## Experiment contract

Every published run should record the Git commit, config and hash, dataset manifest and license, tokenizer revision, preprocessing/split method, hardware/software, precision, random seed, tokens/steps, batch and sequence sizes, optimizer, validation loss, BPB, throughput, peak memory, wall-clock time, exact evaluation commands and raw result artifacts.

## License and model status

Source code is licensed under Apache-2.0. Model weights, datasets, tokenizer assets and third-party components may have separate terms. No pretrained weights are released by this repository at this stage. See [model/data licensing](MODEL_AND_DATA_LICENSES.md) and the [model card](MODEL_CARD.md).

<div align="center">
  <strong>ZERO AI LAB · NEPAL</strong><br/>
  <em>Research from the Himalayas. Built for everyone.</em>
</div>
