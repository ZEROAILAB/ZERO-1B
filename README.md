<div align="center">

  <img src="https://raw.githubusercontent.com/ZEROAILAB/ZEROAILAB/main/zero-ai-lab.svg" alt="ZERO AI Lab" width="320"/>

  <h1>ZERO-1B</h1>
  <p><strong>Research scaffold for a 1-billion-parameter language model</strong></p>
  <p>
    <a href="https://github.com/ZEROAILAB"><img src="https://img.shields.io/badge/ZERO%20AI%20LAB-RESEARCH-0E7490?style=for-the-badge" alt="ZERO AI Lab"/></a>
    <img src="https://img.shields.io/badge/category-Language%20Model-334155?style=for-the-badge" alt="Language Model"/>
    <img src="https://img.shields.io/badge/status-scaffold-64748B?style=for-the-badge" alt="Scaffold"/>
  </p>
  <p><a href="https://github.com/ZEROAILAB">Organization</a> · <a href="https://github.com/ZEROAILAB/ZERO-1B">Repository</a></p>

</div>

---

## Project status

This repository is an early research scaffold for ZERO's 1-billion-parameter language-model work. It is not a claim that a 1B model has been trained, released, or evaluated.

## Research direction

The project is intended to hold model configuration, training experiments, evaluation procedures and reproducible research notes as they are developed.

## Current repository contents

At this stage, the repository contains the project README and license. Model code, tokenizer assets, training data, checkpoints, inference interfaces and evaluation results are not yet published here.

## Planned milestones

1. Define and document the model architecture and configuration.
2. Establish tokenizer and dataset interfaces with licensing and provenance records.
3. Add reproducible training and validation scripts.
4. Add evaluation benchmarks and publish measured results.
5. Publish inference examples and model artifacts only when they are ready.

## Technical study notes

- [Transformer and vector primer](docs/transformer-primer.md) introduces embeddings, self-attention, decoder-only language-model objectives, parameter budgeting, and questions a future implementation must answer.
- [Conceptual architecture diagram](docs/transformer-concept.svg) is an educational reference, not a diagram of implemented ZERO-1B code.

The repository still contains no model implementation, configuration, training data, or checkpoints. The study notes do not select an architecture or report experiment results.

## Contributing

Research proposals and documentation improvements are welcome. Please distinguish proposed work from implemented functionality, and do not upload private datasets, credentials or data without redistribution rights.

## License

See [LICENSE](LICENSE) for the terms applying to this repository.

---

Maintained by [ZERO AI Lab](https://github.com/ZEROAILAB).
