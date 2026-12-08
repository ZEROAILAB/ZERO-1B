# Developer guide

This guide is for engineers who want to understand, debug, extend and contribute to ZERO-1B.

## 1. Project status and boundaries

The repository currently provides a decoder-only Transformer baseline, tokenizer/data utilities, a single-device trainer, checkpoint/resume support, basic metrics and CPU-first tests. It is a research foundation, not a production training platform or pretrained model.

Before implementing a feature, check:
- Is it implemented or only listed as a research candidate?
- Does it need a config field?
- Does it change checkpoint compatibility?
- Can it run on CPU in a tiny test?
- Does it need hardware-specific fallbacks?
- What evidence would show it works?

## 2. Code map

| Path | Responsibility |
|---|---|
| `src/zero1b/config.py` | Strict model configuration parsing and validation |
| `src/zero1b/model/transformer.py` | Transformer blocks, forward pass, generation, parameter counting |
| `src/zero1b/data/batching.py` | uint16 token streams and contiguous next-token batches |
| `src/zero1b/tokenizer/` | Tokenizer diagnostics |
| `src/zero1b/training/trainer.py` | Single-device training loop |
| `src/zero1b/training/schedule.py` | Learning-rate schedule |
| `src/zero1b/training/checkpoint.py` | Atomic checkpoint write and trusted local load |
| `src/zero1b/evaluation/` | Basic loss/BPB helper functions |
| `scripts/` | Tokenizer, corpus encoding and metrics plotting |
| `tests/` | CPU-first behavior tests |

## 3. Local development

Follow [installation.md](installation.md), then:

```bash
ruff check .
pytest
```

Run one test module while iterating:

```bash
pytest tests/test_model.py -q
```

Run the small smoke configuration:

```bash
zero1b inspect --config configs/smoke.json
zero1b smoke --config configs/smoke.json --device cpu
```

## 4. Engineering conventions

- Keep configuration explicit and reject unknown fields.
- Prefer small, typed functions with clear input/output shapes.
- Avoid hidden global state and implicit device changes.
- Preserve deterministic seeds where practical.
- Test CPU correctness before accelerator-specific performance.
- Keep optional dependencies optional.
- Use atomic writes for important artifacts.
- Never put secrets, raw corpora, checkpoints or generated run outputs in Git.
- Do not silently change checkpoint semantics; document migrations.

## 5. Adding a model feature

Recommended sequence:

1. Write a short design note describing the hypothesis.
2. Add config validation and defaults that preserve the baseline.
3. Implement the smallest isolated module.
4. Add forward-shape and finite-output tests.
5. Add backward/gradient tests.
6. Add parity or reference tests where possible.
7. Add a tiny CPU smoke test.
8. Profile on the target hardware.
9. Compare with the baseline at matched tokens, batch, context, data and compute.
10. Document results, limitations and compatibility.

A feature should not become the default because it is fashionable or because a paper reports gains on different hardware.

## 6. Data and tokenizer work

Each corpus needs provenance, license, acquisition date, language/script labels, privacy review, normalization, deduplication and split details. See [data governance](data-governance.md).

For Nepali-first tokenizer work, measure:
- tokens per word / fertility by language and script;
- UTF-8 bytes per token;
- round-trip exactness;
- unknown-token behavior;
- code-switching and Romanized Nepali behavior;
- domain differences (news, literature, conversational, educational, technical).

Do not optimize aggregate tokenizer compression at the cost of silently harming lower-resource languages.

## 7. Checkpoints and security

The current checkpoint loader uses Python serialization. Only load files from trusted sources. Do not deserialize checkpoints received from unknown users or downloaded from untrusted URLs. Treat tokenizer files and dataset artifacts as versioned research inputs.

## 8. Pull request checklist

- [ ] Focused scope and clear motivation
- [ ] Tests added/updated
- [ ] `ruff check .` passes
- [ ] `pytest` passes
- [ ] CPU smoke test passes when model behavior changes
- [ ] Config/checkpoint compatibility documented
- [ ] Hardware-specific behavior has a fallback
- [ ] Data rights and provenance checked
- [ ] No secrets, private data or large generated artifacts committed
- [ ] Claims are supported by reproducible measurements
