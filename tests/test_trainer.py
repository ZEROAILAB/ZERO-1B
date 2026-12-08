import numpy as np

from zero1b.config import ModelConfig
from zero1b.training.trainer import train


def test_tiny_training_and_resume(tmp_path):
    data_dir = tmp_path / "tokens"
    data_dir.mkdir()
    tokens = (np.arange(128, dtype=np.uint16) % 32).astype(np.uint16)
    tokens.tofile(data_dir / "train.bin")
    tokens.tofile(data_dir / "val.bin")
    config = ModelConfig(
        vocab_size=32, context_length=8, hidden_size=16,
        num_layers=1, num_attention_heads=2, intermediate_size=32,
    )
    output = tmp_path / "run"
    checkpoint = train(
        config, data_dir=str(data_dir), out_dir=str(output),
        steps=2, batch_size=2, warmup_steps=0,
        eval_interval=1, eval_batches=1, device_name="cpu",
    )
    assert checkpoint.is_file()
    assert (output / "best.pt").is_file()
    assert len((output / "metrics.jsonl").read_text().splitlines()) == 2

    resumed = train(
        config, data_dir=str(data_dir), out_dir=str(output),
        steps=3, batch_size=2, warmup_steps=0,
        eval_interval=1, eval_batches=1, device_name="cpu",
        resume=str(checkpoint),
    )
    assert resumed.is_file()
    assert len((output / "metrics.jsonl").read_text().splitlines()) == 3
