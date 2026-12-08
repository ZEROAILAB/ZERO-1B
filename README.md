# ZERO-1B

<div align="center">
  <img src="assets/zero-mark.svg" alt="ZERO AI Lab mark" width="104" />
  <h3>A Nepali-first language-model research foundation</h3>
  <p><strong>ZERO AI LAB · NEPAL</strong></p>
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-8BB9CC?style=flat-square" alt="Apache 2.0" /></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-23384D?style=flat-square" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/PyTorch-2.2%2B-E58E6A?style=flat-square" alt="PyTorch 2.2+" />
    <img src="https://img.shields.io/badge/Status-Research%20Foundation-7696A8?style=flat-square" alt="Research foundation" />
  </p>
  <p><em>Build carefully. Measure honestly. Make intelligence accessible.</em></p>
</div>

---

ZERO-1B is an open research-engineering project from **ZERO AI Lab, Nepal**. Its goal is to develop a reproducible language-model training stack with a Nepali-first, multilingual research agenda.

> **Status:** foundational code and research tooling. This repository is not a pretrained model release. A model definition, successful smoke test, or falling training loss does not establish language capability.

## What we are building

| Layer | Scope |
|---|---|
| Data | Source manifests, licensing, provenance, privacy review, deduplication |
| Tokenizer | Multilingual BPE research and per-language fertility / bytes-per-token |
| Model | Decoder-only Transformer baseline and controlled architecture ablations |
| Training | Reproducible runs, gradient accumulation, validation, checkpoint / resume |
| Evaluation | Per-language loss, bits-per-byte, contamination-aware evaluation |
| Inference | Generation, latency and throughput benchmarks; later KV-cache support |

## Research principles

- **Readable engineering:** explicit interfaces and small modules.
- **Correctness before scale:** test tiny configurations before expensive runs.
- **Language-aware measurement:** report language and script breakdowns, not only aggregate scores.
- **Reproducibility:** version code, configs, tokenizer, dataset manifests, hardware and evaluation commands.
- **Responsible data:** downloadable does not automatically mean legally or ethically usable.
- **Honest reporting:** no fabricated benchmarks or unsupported capability claims.

## Quick start

Python 3.10+ and a PyTorch build appropriate for your hardware are required.

```bash
git clone https://github.com/ZEROAILAB/ZERO-1B.git
cd ZERO-1B
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run checks:

```bash
ruff check .
pytest
```

Inspect model size without allocating its parameters:

```bash
zero1b inspect --config configs/zero1b_base.json
```

The current base config calculates to **1,043,763,200 unique parameters**. This is a configuration-derived count for the checked-in baseline architecture, not evidence of a trained model. Its weights alone require approximately 3.89 GiB in FP32 or 1.94 GiB in BF16. Training requires substantially more memory for gradients, optimizer state, activations and runtime overhead.

Run a CPU smoke test:

```bash
zero1b smoke --config configs/smoke.json --device cpu
```

Train a small experiment after preparing tokenized data:

```bash
zero1b train --config configs/smoke.json --data-dir data/tiny --out-dir runs/smoke --steps 100 --device cpu
```

The 1B-class configuration is not intended for laptop smoke tests.

## Architecture baseline

The initial implementation is a pre-normalized decoder-only Transformer with causal self-attention, learned absolute positions, GELU MLP blocks, LayerNorm and optional tied token/output embeddings. The parameter inspector calculates unique model parameters directly from the architecture definition without allocating large tensors.

Candidate improvements such as RoPE, RMSNorm, SwiGLU, grouped-query attention, optimized attention kernels, KV-cache decoding and alternative optimizers are tracked as experiments, not assumed upgrades. Each change must pass correctness tests and matched-budget evaluation before becoming a default.

## Research roadmap

See [docs/research.md](docs/research.md).

- [x] Transparent decoder-only Transformer baseline
- [x] CPU-first smoke tests and model parameter inspection
- [x] Single-device pretraining loop with validation and resumable checkpoints
- [x] Tokenizer training and uint16 corpus-encoding utilities
- [ ] Dataset manifest validation, deduplication and provenance reports
- [ ] Per-language loss and bits-per-byte evaluation reports
- [ ] Inference throughput benchmarks and KV-cache
- [ ] Architecture ablations: RoPE, RMSNorm, SwiGLU, GQA
- [ ] Capability-gated BF16 and optimized attention
- [ ] DDP / FSDP after single-device correctness is established

## Experiment contract

Every published run should include:

1. Git commit SHA and exact config (plus config hash).
2. Dataset manifest, sources, license terms, preprocessing and split procedure.
3. Tokenizer version and per-language fertility / compression metrics.
4. Hardware, software versions, precision, topology and random seeds.
5. Training tokens, steps, global batch size, sequence length and optimizer.
6. Train / validation loss, BPB, throughput, peak memory and wall-clock.
7. Exact evaluation dataset versions, commands and raw result artifacts.

## Repository layout

```text
.
├── assets/                 # ZERO visual identity
├── configs/                # model and smoke-test configurations
├── docs/                   # architecture, data, training, evaluation, research
├── scripts/                # data and tokenizer utilities
├── src/zero1b/
│   ├── model/              # Transformer implementation
│   ├── data/               # token datasets and batching
│   ├── training/           # trainer and checkpoint utilities
│   ├── tokenizer/          # tokenizer diagnostics
│   └── evaluation/         # evaluation metrics
└── tests/                  # CPU-first tests
```

## License

Source code is licensed under Apache-2.0. Model weights, datasets, tokenizer assets and third-party components may have separate terms. See [MODEL_AND_DATA_LICENSES.md](MODEL_AND_DATA_LICENSES.md).

<div align="center">
  <strong>ZERO AI LAB · NEPAL</strong><br />
  <em>Research from the Himalayas. Built for everyone.</em>
</div>
