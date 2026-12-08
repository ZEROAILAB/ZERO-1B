# ZERO-1B experiment record

Copy this template for each research experiment. Keep one record per controlled question.

## Identity

- Experiment ID:
- Research owner:
- Date:
- Git commit SHA:
- Branch:
- Status: proposed / running / completed / rejected
- Related issue or PR:

## Hypothesis

- Question:
- Expected mechanism:
- Why this matters to ZERO's target languages or engineering constraints:

## Variables

- Baseline:
- Treatment:
- Single primary variable changed:
- Fixed variables:
- Random seeds:
- Model config and hash:

## Data and tokenizer

- Dataset name/version:
- Source manifest:
- License and usage permission:
- Language/script/domain breakdown:
- Train/validation/test split:
- Deduplication and contamination checks:
- Tokenizer revision:
- Vocabulary size:
- Fertility and bytes/token:

## Compute and environment

- Hardware / accelerator:
- CPU / RAM:
- GPU model and memory:
- OS / Python / PyTorch:
- Precision:
- Batch size / gradient accumulation:
- Context length:
- Training tokens / steps:
- Optimizer / learning-rate schedule:
- Wall-clock:
- Peak memory:
- Throughput:

## Results

- Training loss:
- Validation loss:
- BPB:
- Per-language results:
- Throughput:
- Stability / failures:
- Raw artifact paths:
- Plot paths:

## Interpretation

- What changed?
- Is the difference larger than run-to-run variability?
- Were budgets and evaluation conditions matched?
- What are the limitations?
- What did not work?
- Does evidence support the hypothesis?

## Decision

- Reject / defer / repeat / adopt for further experiments:
- Follow-up experiment:
- Reviewer:
- Date reviewed:

## Reproduction commands

Paste exact commands and environment setup. A reader should not need undocumented assumptions to reproduce the result.
