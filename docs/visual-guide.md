# Visual and scientific graph guide

The SVGs in `assets/diagrams/` are original explanatory diagrams authored for this repository. They describe mathematical or software concepts; they are not copied paper figures and are not experimental results.

## Diagrams

### Decoder-only Transformer block
![Transformer block](../assets/diagrams/transformer-block.svg)

Shows the implemented pre-norm block at a conceptual level: residual path, causal self-attention, residual path, MLP, and final hidden representation. The actual implementation details are defined by the source code and [architecture guide](architecture.md).

### Data and training pipeline
![Training pipeline](../assets/diagrams/training-pipeline.svg)

Shows the research workflow from licensed source data through preprocessing, tokenizer, token IDs, training, checkpoints and evaluation. It is a target workflow map; not every governance automation step is implemented yet.

### Causal attention matrix
![Attention matrix](../assets/diagrams/attention-matrix.svg)

A schematic lower-triangular causal mask. Filled cells indicate positions that may be attended to; blank cells represent future positions blocked for autoregressive prediction. It is not a measured attention heatmap from a trained model.

### Coordinate geometry
![Coordinate geometry](../assets/diagrams/coordinate-geometry.svg)

Illustrates a vector, its coordinates, magnitude and a 2D rotation. It supports the [mathematics guide](mathematics.md).

### Matrix multiplication
![Matrix multiplication](../assets/diagrams/matrix-multiplication.svg)

Shows compatible matrix dimensions and the resulting matrix shape. It is an educational schematic.

## Plot actual training metrics

The repository includes `scripts/plot_training_metrics.py`. It reads the JSON Lines file written by the trainer and produces plots from recorded values:

```bash
python -m pip install -e ".[viz]"
python scripts/plot_training_metrics.py runs/experiment/metrics.jsonl --out-dir runs/experiment/plots
```

The script plots only metrics present in the log. Validation loss may appear only on evaluation steps. Learning-rate values are plotted from each record. Never interpolate missing validation observations and present them as measured values.

## How to publish a scientific figure

Every figure should state:
- what is measured and its unit;
- source dataset and version;
- model/config and exact commit;
- hardware/software and precision;
- number of seeds/runs and aggregation method;
- uncertainty or variability where relevant;
- whether values are measured, derived or schematic.

Do not draw synthetic curves and label them as ZERO-1B results. For architecture illustrations, label them as diagrams. For actual experiment plots, retain the raw JSONL and the script used to generate the figure.
