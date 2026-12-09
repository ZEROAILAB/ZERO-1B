# Installation and environment setup

This guide installs the current ZERO-1B research foundation. It does not download pretrained weights because this repository does not currently publish them.

## 1. Requirements

- Python 3.10 or newer (Python 3.11 is used in CI).
- Git.
- A virtual environment.
- PyTorch installed for the target operating system and accelerator.
- Optional: the `tokenizers` package for tokenizer training, and Matplotlib for charts.

Check your environment:

```bash
python3 --version
git --version
```

## 2. Clone and create an environment

```bash
git clone https://github.com/ZEROAILAB/ZERO-1B.git
cd ZERO-1B
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows PowerShell, activate with `.venv\\Scripts\\Activate.ps1`.

## 3. Install PyTorch for your hardware

PyTorch wheel commands change with release, OS, Python version and accelerator. Use the official selector at https://pytorch.org/get-started/locally/ rather than copying a stale CUDA command from an old blog post.

### macOS / Apple Silicon

Install the macOS PyTorch build selected by the official installer. Apple Silicon acceleration is exposed through the MPS backend when supported by the installed PyTorch and macOS versions.

```bash
python -m pip install torch
python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())
PY
```

Use `--device mps` only when MPS is available. Keep a CPU smoke test as the portable baseline.

### Linux / NVIDIA CUDA

Select the CUDA wheel matching the current PyTorch selector and your supported driver. Then verify:

```bash
python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

A CUDA-enabled wheel does not replace a compatible NVIDIA driver. Do not assume the CUDA toolkit installed system-wide is the same thing as the CUDA runtime bundled with a PyTorch wheel.

### CPU-only

For CI, containers or machines without an accelerator, use the official CPU wheel index:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
```

## 4. Install ZERO-1B

```bash
python -m pip install -e ".[dev,data,viz]"
```

Extras:
- `dev`: pytest and Ruff.
- `data`: Hugging Face Tokenizers and tqdm.
- `viz`: Matplotlib for charts from real training metrics.

If you only need model code and tests, use `python -m pip install -e ".[dev]"`.

## 5. Verify installation

```bash
python -c "import torch, zero1b; print(torch.__version__); print(zero1b.__file__)"
ruff check .
pytest
zero1b inspect --config configs/zero1b_base.json
zero1b smoke --config configs/smoke.json --device cpu
```

## 6. Prepare a tokenizer and token streams

Tokenizer training requires a plain-text corpus file whose data rights and provenance have already been reviewed. Example:

```bash
python scripts/train_tokenizer.py --input data/curated/train.txt --output artifacts/tokenizer.json --vocab-size 16000
python scripts/encode_corpus.py --tokenizer artifacts/tokenizer.json --input data/curated/train.txt --output data/encoded/train.bin
python scripts/encode_corpus.py --tokenizer artifacts/tokenizer.json --input data/curated/validation.txt --output data/encoded/val.bin
```

Check each script's `--help` output for the exact supported arguments in the checked-out version. The tokenizer vocabulary must match the model configuration. Keep raw corpora and generated binary data out of Git.

## 7. Run a small experiment

```bash
zero1b train --config configs/smoke.json --data-dir data/encoded --out-dir runs/smoke --steps 100 --device cpu
```

Use the 1B configuration only after estimating memory for parameters, gradients, optimizer state, activations, temporary buffers and checkpoint storage. Weight size by itself is not a training-memory estimate.

## 8. Common problems

| Symptom | Check |
|---|---|
| `command not found: zero1b` | Activate `.venv` and rerun `python -m pip install -e ".[dev,data,viz]"`. |
| `No module named zero1b` | Confirm the repository root and editable install. |
| MPS unavailable | Verify PyTorch/macOS support; run CPU smoke tests meanwhile. |
| CUDA unavailable | Verify NVIDIA driver and that the installed PyTorch wheel is CUDA-enabled. |
| Token ID exceeds vocabulary | Tokenizer and model `vocab_size` must match. |
| Missing `train.bin` or `val.bin` | Encode both train and validation text streams into the selected data directory. |
| Out-of-memory | Reduce batch/context for a smoke test; do not treat a smaller run as validation of 1B-scale training. |

## Security and reproducibility

Do not commit secrets, personal information, private corpora, raw data or checkpoints. Record exact package versions, Git SHA, hardware, data manifest and command lines for every research run. Only load checkpoint files from trusted sources.
