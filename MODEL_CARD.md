# ZERO-1B model card

## Status

Research architecture and training foundation under development. No public pretrained checkpoint is asserted by this repository.

## Intended scope

Research on a Nepali-first language-model foundation and transparent multilingual evaluation.

## Target languages

Nepali, Maithili, Bhojpuri, Newari, Tamang, Tharu, Gurung and Sanskrit are priority research languages; Hindi and English are additional research languages. Actual capability must be measured per language and script.

## Architecture

See [docs/architecture.md](docs/architecture.md). The current code implements a decoder-only Transformer baseline.

## Data

No final training corpus is declared. Source-level license review, privacy assessment, provenance, deduplication and contamination audits are required.

## Limitations

Randomly initialized weights do not provide language understanding. Smoke tests validate software paths only. No safety, factuality, robustness or benchmark claims are made without evaluation artifacts.

## Weights

No pretrained weights are released at this stage.
