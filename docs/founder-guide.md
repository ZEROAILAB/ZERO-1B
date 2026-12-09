# Founder and project guide

This document explains the project in terms of product strategy, research risk, milestones and evidence. It is not an investor performance claim or a promise that a 1B parameter model will be competitive.

## 1. What ZERO-1B is

ZERO-1B is the engineering and research repository for a Nepali-first multilingual language-model effort. The near-term deliverable is a reproducible pipeline that can be inspected, tested and improved by outside developers.

The current repository is software infrastructure. It is not yet a trained foundation model, a hosted API, a validated commercial product or proof of language capability.

## 2. Why a Nepali-first agenda matters

Nepali and other regional languages have distinct scripts, morphology, spelling variation, code-switching and data availability challenges. A credible research programme must measure these conditions directly rather than infer performance from English benchmarks.

Research priorities include Nepali, Maithili, Bhojpuri, Newari, Tamang, Tharu, Gurung and Sanskrit, with Hindi and English as useful comparison languages.

## 3. Milestones and exit evidence

| Stage | Deliverable | Evidence required before moving on |
|---|---|---|
| A. Engineering foundation | Reproducible code, tests, configs, install docs | CI green, local tests, clean smoke test |
| B. Data foundation | Licensed, documented, deduplicated corpora | Source manifest, rights review, quality report |
| C. Tokenizer research | Language-aware tokenizer candidates | Fertility, bytes/token, round-trip and script reports |
| D. Small-scale training | Stable baseline runs | Reproducible loss curves, throughput, memory and checkpoints |
| E. Architecture experiments | Controlled RoPE/RMSNorm/SwiGLU/GQA studies | Matched-budget comparisons and ablation report |
| F. Scale-up | Multi-GPU training system | Hardware profiling, distributed correctness, recovery tests |
| G. Product validation | A usable model/API and user workflows | Independent evaluations, safety tests, user evidence, operating cost |

A milestone is complete when its evidence exists, not when a checklist item has been renamed to "done".

## 4. Metrics that matter

### Research and engineering
- training/validation loss and BPB;
- per-language and per-domain evaluation;
- tokenizer fertility and bytes/token;
- tokens/second, GPU utilization and peak memory;
- checkpoint recovery success;
- reproducibility across seeds and machines.

### Product and operating
- task success on real Nepali workflows;
- latency and availability;
- inference cost per request/token;
- user retention and repeat usage;
- error severity and human escalation;
- data provenance and policy compliance.

Do not use parameter count, total dataset terabytes, social-media reach or a demo video as substitutes for measured utility.

## 5. Resource planning

Before a 1B training run, estimate:
- model parameter storage for selected dtype;
- gradient storage;
- optimizer states;
- activation memory by batch and context;
- attention workspace and temporary buffers;
- communication buffers for distributed training;
- checkpoint size and storage throughput;
- data-loader and preprocessing throughput.

The model weights alone are only a lower bound. Profile a small run, extrapolate cautiously, then validate the estimate on the target hardware.

## 6. Research governance

- Keep source code, data, tokenizer and model-weight licenses distinct.
- Track dataset origin, permissions, privacy and removal obligations.
- Maintain train/validation/test separation and contamination checks.
- Document safety limitations and intended uses.
- Publish negative findings and known gaps.
- Do not imply that a benchmark score guarantees real-world quality.

## 7. Communication standard

Use precise status language:
- "implemented" means code exists;
- "tested" means a named test or run passed;
- "measured" means a recorded experiment exists;
- "validated" means evidence supports a defined claim;
- "planned" means not yet implemented.

A public project page should link to model cards, dataset manifests, evaluation protocols, release notes and exact commit SHAs. Trust compounds when the project is candid about what it has not done yet.
